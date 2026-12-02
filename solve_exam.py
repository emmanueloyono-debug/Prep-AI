"""Full-exam orchestrator for PrepMyFuture (Listening + Reading, all phases).

Attaches to an open exam overview tab (e.g. continue_user_exam?id=2610806),
finds every unfinished part (Start / Continue), solves all questions in that
part (Listening via solve_listening, Reading via solve_page with Part 5 batching),
clicks Validate, records the score, and moves to the next phase until the entire
exam is completed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from dotenv import load_dotenv
from google import genai
from google.genai import types

import llm_router
import solve_listening
import solve_page

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"

EXAM_ROWS_JS = r"""(() => {
    const rows = Array.from(document.querySelectorAll('.row.row-list'));
    const phases = rows.map((row, idx) => {
        const links = Array.from(row.querySelectorAll('a')).map(a => ({
            text: (a.innerText || '').trim(),
            href: a.getAttribute('href') || '',
        }));
        const hasResults = links.some(l => /results|résultats/i.test(l.text));
        const action = links.find(l => /start|continue|resume|commencer|continuer/i.test(l.text)) || null;
        const clone = row.cloneNode(true);
        clone.querySelectorAll('a, button').forEach(n => n.remove());
        const title = (clone.innerText || '').trim().replace(/\s+/g, ' ');
        return {idx: idx + 1, title, hasResults, action};
    }).filter(p => p.title);
    return JSON.stringify({url: location.href, phases});
})()"""

VERIFY_ANSWERS_JS = r"""(() => {
    const inputs = Array.from(document.querySelectorAll('input[id^="answers_"][id$="_answer"]'));
    const unanswered = inputs.filter(i => !i.value || i.value === '0').map(i => i.id);
    return JSON.stringify({total: inputs.length, answered: inputs.length - unanswered.length, unanswered, url: location.href});
})()"""

SUBMIT_JS = r"""(() => {
    const btn = document.querySelector('#select, input[type="submit"], button[type="submit"]');
    if (!btn) return JSON.stringify({ok: false, reason: 'submit_not_found'});
    btn.scrollIntoView({block: 'center'});
    btn.click();
    return JSON.stringify({ok: true, text: btn.value || btn.innerText || ''});
})()"""

SCORE_JS = r"""(() => {
    const text = (document.body.innerText || '').trim();
    const pct = text.match(/\b\d{1,3}%\b/);
    const lines = text.split('\n').map(l => l.trim()).filter(Boolean)
        .filter(l => /%|right|wrong|without|score|summary/i.test(l));
    return JSON.stringify({url: location.href, pct: pct ? pct[0] : null, summaryLines: lines.slice(0, 8)});
})()"""


def eval_js(cdp: Any, sid: str, expr: str, *, await_promise: bool = False) -> Any:
    res = cdp(
        "Runtime.evaluate",
        sid,
        expression=expr,
        returnByValue=True,
        awaitPromise=await_promise,
    )
    val = res.get("result", {}).get("value")
    return json.loads(val) if isinstance(val, str) else val


async def navigate_and_wait(cdp: Any, sid: str, url: str, ready_js: str, timeout_s: float = 35.0) -> None:
    cdp("Page.navigate", sid, url=url)
    deadline = time.monotonic() + timeout_s
    await asyncio.sleep(1.5)
    while time.monotonic() < deadline:
        try:
            ready = cdp("Runtime.evaluate", sid, expression=ready_js, returnByValue=True).get("result", {}).get("value")
            if ready:
                return
        except Exception:
            pass
        await asyncio.sleep(0.75)
    raise TimeoutError(f"Timed out waiting for page ready at {url}")


def dedupe_audio_formats(audio_list: list[dict[str, str]]) -> list[dict[str, str]]:
    """When a site provides both .mp3 and .aac for the same clip, keep .mp3 only to save bandwidth/tokens."""
    by_stem: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for item in audio_list:
        src = item.get("src", "")
        if not src:
            continue
        base = src.split("?")[0].split("#")[0]
        stem, ext = os.path.splitext(base)
        ext = ext.lower()
        if stem not in by_stem:
            by_stem[stem] = item
            order.append(stem)
        elif ext == ".mp3":
            by_stem[stem] = item
    return [by_stem[s] for s in order]


def batch_standalone_reading_groups(groups: list[dict[str, Any]], batch_size: int = 10) -> list[dict[str, Any]]:
    """Combine standalone single-question cards (e.g. TOEIC Part 5) into batches of 10."""
    batched: list[dict[str, Any]] = []
    buffer: list[dict[str, Any]] = []

    def flush_buffer() -> None:
        nonlocal buffer
        if not buffer:
            return
        batched.append(
            {
                "support_id": f"part5_batch_{len(batched) + 1}",
                "passage_text": "",
                "images": [],
                "questions": buffer,
            }
        )
        buffer = []

    for g in groups:
        is_standalone = not g.get("passage_text") and not g.get("images") and len(g.get("questions", [])) == 1
        if is_standalone:
            buffer.append(g["questions"][0])
            if len(buffer) >= batch_size:
                flush_buffer()
        else:
            flush_buffer()
            batched.append(g)
    flush_buffer()
    return batched


def click_reading_selection(cdp: Any, sid: str, q: dict[str, Any], chosen_opt: dict[str, Any]) -> dict[str, Any]:
    click_js = f"""(() => {{
        const lbl = document.querySelector('.answer-label[data-fieldid="{chosen_opt["fieldid"]}"]');
        if (!lbl) return JSON.stringify({{ok: false, reason: 'label_not_found'}});
        lbl.scrollIntoView({{block: 'center'}});
        lbl.click();
        const hidden = document.getElementById('answers_{q["question_id"]}_answer');
        if (hidden && hidden.value !== '{chosen_opt["answernb"]}') {{
            hidden.value = '{chosen_opt["answernb"]}';
            hidden.dispatchEvent(new Event('change', {{bubbles: true}}));
        }}
        return JSON.stringify({{ok: true, value: hidden ? hidden.value : 'clicked'}});
    }})()"""
    return eval_js(cdp, sid, click_js)


async def solve_current_exercise(
    cdp: Any,
    sid: str,
    google_clients: list[genai.Client],
    groq_clients: list[Any],
    active_models: list[str],
    phase_title: str,
    concurrency: int = 2,
) -> dict[str, Any]:
    is_listening = bool(
        cdp(
            "Runtime.evaluate",
            sid,
            expression="document.querySelectorAll('audio, source[src*=\"audio\"]').length > 0",
            returnByValue=True,
        )
        .get("result", {})
        .get("value")
    )

    if is_listening:
        data = eval_js(cdp, sid, solve_listening.EXTRACT_LISTENING_JS)
        if "error" in data:
            raise RuntimeError(data["error"])
        groups = solve_listening.split_per_card_audio_groups(data["groups"])
        total_q = data["questionCount"]
        print(f"    Mode: LISTENING | {len(groups)} group(s), {total_q} question(s) (concurrency={concurrency})", flush=True)

        prepared: list[tuple[int, dict[str, Any], list[tuple[str, bytes, str]], list[tuple[str, bytes, str]]]] = []
        for idx, grp in enumerate(groups, start=1):
            raw_audio: list[dict[str, str]] = list(grp.get("audio", []))
            for q in grp["questions"]:
                raw_audio.extend(q.get("audio", []))
            audio_srcs = dedupe_audio_formats(raw_audio)
            if not audio_srcs and data.get("pageAudio") and len(groups) == 1:
                audio_srcs = dedupe_audio_formats(data["pageAudio"])

            audio_items: list[tuple[str, bytes, str]] = []
            for a in audio_srcs:
                loaded = solve_listening.load_local_or_url_audio(cdp, sid, a["src"])
                if loaded:
                    audio_items.append((a["src"], loaded[0], loaded[1]))

            raw_imgs: list[dict[str, str]] = list(grp.get("images", []))
            for q in grp["questions"]:
                raw_imgs.extend(q.get("images", []))
            seen_img: set[str] = set()
            image_items: list[tuple[str, bytes, str]] = []
            for im in raw_imgs:
                src = im.get("src", "")
                if not src or src in seen_img:
                    continue
                seen_img.add(src)
                loaded = solve_listening.fetch_media_bytes_via_tab(cdp, sid, src, "image")
                if loaded:
                    image_items.append((src, loaded[0], loaded[1]))

            prepared.append((idx, grp, audio_items, image_items))

        sem = asyncio.Semaphore(max(1, concurrency))

        async def solve_one_listen(
            item: tuple[int, dict[str, Any], list[tuple[str, bytes, str]], list[tuple[str, bytes, str]]]
        ) -> tuple[int, dict[str, Any], list[Any], str]:
            idx, grp, audio_items, image_items = item
            async with sem:
                try:
                    decisions, used_model = await asyncio.to_thread(
                        solve_listening.solve_listening_group_with_gemini,
                        google_clients,
                        grp,
                        audio_items,
                        image_items,
                        list(active_models),
                        None,
                        groq_clients,
                    )
                    return idx, grp, decisions, used_model
                except Exception as exc:
                    print(f"      [!] Group {idx} failed after retries ({str(exc)[:100]}); skipping.", flush=True)
                    return idx, grp, [], "failed"

        solved_listen = await asyncio.gather(*(solve_one_listen(item) for item in prepared))
        solved_listen.sort(key=lambda x: x[0])

        for idx, grp, decisions, used_model in solved_listen:
            by_qid = {d.question_id: d for d in decisions}
            for q in grp["questions"]:
                dec = by_qid.get(q["question_id"]) or by_qid.get(q["number"])
                if not dec:
                    print(f"      [!] Missing decision for Q{q['number']}", flush=True)
                    continue
                chosen_opt = next(
                    (o for o in q["options"] if o["letter"].upper() == dec.chosen_letter.upper()), None
                )
                if not chosen_opt:
                    print(f"      [!] Option {dec.chosen_letter} not found for Q{q['number']}", flush=True)
                    continue
                cval = solve_listening.click_option_in_tab(cdp, sid, q, chosen_opt)
                status = "OK" if cval.get("ok") else f"ERR:{cval}"
                print(f"      Q{q['number']:>2} -> {dec.chosen_letter} [{status}] ({used_model}) | {dec.evidence[:60]}", flush=True)
    else:
        data = eval_js(cdp, sid, solve_page.EXTRACT_JS)
        if "error" in data:
            raise RuntimeError(data["error"])
        groups = batch_standalone_reading_groups(data["groups"], batch_size=10)
        total_q = data["questionCount"]
        print(f"    Mode: READING | {len(groups)} batch(es), {total_q} question(s) (concurrency={concurrency})", flush=True)

        sem = asyncio.Semaphore(max(1, concurrency))

        async def solve_one_read(idx: int, grp: dict[str, Any]) -> tuple[int, dict[str, Any], list[Any], str]:
            async with sem:
                try:
                    decisions, used_model = await asyncio.to_thread(
                        solve_page.solve_group_with_gemini,
                        google_clients,
                        grp,
                        list(active_models),
                        groq_clients,
                    )
                    return idx, grp, decisions, used_model
                except Exception as exc:
                    print(f"      [!] Batch {idx} failed after retries ({str(exc)[:100]}); skipping.", flush=True)
                    return idx, grp, [], "failed"

        solved_read = await asyncio.gather(*(solve_one_read(idx, grp) for idx, grp in enumerate(groups, start=1)))
        solved_read.sort(key=lambda x: x[0])

        for idx, grp, decisions, used_model in solved_read:
            by_qid = {d.question_id: d for d in decisions}
            for q in grp["questions"]:
                dec = by_qid.get(q["question_id"]) or by_qid.get(q["number"])
                if not dec:
                    print(f"      [!] Missing decision for Q{q['number']}", flush=True)
                    continue
                chosen_opt = next(
                    (o for o in q["options"] if o["letter"].upper() == dec.chosen_letter.upper()), None
                )
                if not chosen_opt:
                    print(f"      [!] Option {dec.chosen_letter} not found for Q{q['number']}", flush=True)
                    continue
                cval = click_reading_selection(cdp, sid, q, chosen_opt)
                status = "OK" if cval.get("ok") else f"ERR:{cval}"
                print(f"      Q{q['number']:>2} -> {dec.chosen_letter} [{status}] ({used_model}) | {dec.evidence[:60]}", flush=True)

    vres = eval_js(cdp, sid, VERIFY_ANSWERS_JS)
    print(f"    Verification: {vres['answered']}/{vres['total']} answered (unanswered: {len(vres['unanswered'])})", flush=True)

    if vres["total"] > 0 and vres["answered"] == 0:
        raise RuntimeError(f"0/{vres['total']} questions answered for '{phase_title}'; refusing to click Validate.")

    sres = eval_js(cdp, sid, SUBMIT_JS)
    print(f"    Clicked Validate: {sres}", flush=True)

    # Wait for results page
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        await asyncio.sleep(1.5)
        try:
            cur_url = cdp("Runtime.evaluate", sid, expression="location.href", returnByValue=True).get("result", {}).get("value", "")
            if "exercise_results" in str(cur_url) or "results" in str(cur_url):
                break
        except Exception:
            pass

    score: dict[str, Any] = {}
    for _ in range(5):
        await asyncio.sleep(1.0)
        try:
            candidate = eval_js(cdp, sid, SCORE_JS)
            if isinstance(candidate, dict) and candidate.get("summaryLines"):
                score = candidate
                break
        except Exception:
            pass
    lines = score.get("summaryLines", []) if isinstance(score, dict) else []
    pct = (score.get("pct") if isinstance(score, dict) else None) or next((l for l in lines if "%" in l and "progress" not in l.lower()), "?")
    print(f"    Score for '{phase_title}': {pct} ({' | '.join(lines[:4])})", flush=True)
    return {"title": phase_title, "answered": f"{vres['answered']}/{vres['total']}", "pct": pct, "lines": lines}


async def run_exam(match_query: str | None, model_override: str | None = None, concurrency: int = 2) -> None:
    google_keys, groq_keys = llm_router.load_api_keys(ENV_FILE)
    if not google_keys and not groq_keys:
        raise RuntimeError(f"No GOOGLE_API_KEY or GROQ_API_KEY found in {ENV_FILE}")
    print(f"[*] Loaded {len(google_keys)} Google Gemini key(s) (Gemini-only mode).", flush=True)

    from browser_use import Browser

    print("[*] Attaching to your open Google Chrome (full-exam mode)...", flush=True)
    browser = Browser("chrome", keep_alive=True)
    await asyncio.wait_for(browser.start(), timeout=20)
    cdp = browser._cdp()

    try:
        target = solve_listening.pick_target_tab(cdp, match_query)
    except RuntimeError as exc:
        if match_query and match_query.startswith("id="):
            # Also try matching just the numeric ID (e.g. user_exam_id=2610854)
            try:
                target = solve_listening.pick_target_tab(cdp, match_query.removeprefix("id="))
            except RuntimeError:
                target = None
        else:
            target = None
        if target is None:
            print(f"\n[!] {exc}", flush=True)
            if sys.stdin.isatty():
                target = solve_listening.pick_target_tab(cdp, None)
            else:
                raise SystemExit(1) from None

    target_id = target["targetId"]
    cdp("Target.activateTarget", targetId=target_id)
    sid = cdp("Target.attachToTarget", targetId=target_id, flatten=True)["sessionId"]

    # If the tab is inside a sub-exercise of an exam (user_exam_id=...), return to the exam overview
    cur_url = str(cdp("Runtime.evaluate", sid, expression="location.href", returnByValue=True).get("result", {}).get("value", ""))
    if "continue_user_exam" not in cur_url and "user_exam_id=" in cur_url:
        import re as _re
        m = _re.search(r"user_exam_id=(\d+)", cur_url)
        if m:
            overview_url = f"https://prepmyfuture.com/platform/product_tabs/practice_tab/continue_user_exam?id={m.group(1)}"
            print(f"[*] Tab is inside an exercise; returning to exam overview: {overview_url}", flush=True)
            await navigate_and_wait(cdp, sid, overview_url, "document.querySelectorAll('.row.row-list').length > 0")

    overview = eval_js(cdp, sid, EXAM_ROWS_JS)
    exam_url = overview["url"]
    phases = overview["phases"]
    print(f"[*] Locked to exam: {exam_url}", flush=True)
    print(f"[*] Found {len(phases)} total phase(s):", flush=True)
    for p in phases:
        status = "DONE" if p["hasResults"] else ("PENDING" if p["action"] else "NO_ACTION")
        print(f"    [{p['idx']}] {p['title']} -> {status}", flush=True)

    google_clients = llm_router.make_google_clients(google_keys, timeout_ms=90000)
    groq_clients: list[Any] = []  # Gemini-only mode by default
    base_models = [model_override] if model_override else list(llm_router.GOOGLE_MODELS)
    active_models = llm_router.preflight_google_models(google_clients, base_models)
    results_summary: list[dict[str, Any]] = []
    started = time.monotonic()

    pending = [p for p in phases if not p["hasResults"] and p["action"]]
    for p in pending:
        phase_url = urljoin(exam_url, p["action"]["href"])
        print(f"\n=== Phase {p['idx']}/{len(phases)}: {p['title']} ===", flush=True)
        await navigate_and_wait(
            cdp,
            sid,
            phase_url,
            "document.querySelectorAll('.answer-label, input[type=radio]').length > 0",
        )
        res = await solve_current_exercise(cdp, sid, google_clients, groq_clients, active_models, p["title"], concurrency=concurrency)
        results_summary.append(res)

        print(f"    Returning to exam overview...", flush=True)
        await navigate_and_wait(
            cdp,
            sid,
            exam_url,
            "document.querySelectorAll('.row.row-list').length > 0",
        )

    elapsed = time.monotonic() - started
    print("\n================ FULL EXAM SUMMARY ================", flush=True)
    for r in results_summary:
        print(f"  {r['title']} -> {r['pct']} ({r['answered']})", flush=True)
    print(f"Total time: {elapsed:.1f}s", flush=True)
    print("===================================================\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve and validate all phases of a PrepMyFuture exam.")
    parser.add_argument("--match", help="Substring of the exam tab URL or ID (optional: opens tab picker if omitted).")
    parser.add_argument("--model", help="Optional Gemini model override.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Number of question groups to solve in parallel (default: 2).",
    )
    args = parser.parse_args()
    asyncio.run(run_exam(args.match, model_override=args.model, concurrency=args.concurrency))


if __name__ == "__main__":
    main()