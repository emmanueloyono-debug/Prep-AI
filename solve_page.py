"""High-accuracy, page-locked structured quiz solver for attached Chrome tabs.

Design goals:
- Strictly locked to the exact target Chrome tab (zero navigation, cannot leave the page).
- Extracts each reading passage + its linked questions in clean groups (zero truncation).
- Downloads and attaches any passage images (e.g. charts/emails/notices) natively to Gemini.
- Solves one passage group at a time with structured JSON output + evidence-grounded reasoning.
- Clicks each selected option via the DOM, verifies 100% answered, and optionally submits.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import random
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"

MODEL_CANDIDATES = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]


class QuestionDecision(BaseModel):
    question_id: str = Field(description="Exact question_id string from the prompt.")
    evidence: str = Field(
        description="Short exact quote or fact from the passage/image that proves the answer."
    )
    chosen_letter: Literal["A", "B", "C", "D"] = Field(
        description="Single best answer letter (A, B, C, or D)."
    )


class GroupAnswers(BaseModel):
    answers: list[QuestionDecision]


EXTRACT_JS = r"""(() => {
    const form = document.querySelector('.question form') || document.querySelector('form');
    if (!form) return JSON.stringify({error: 'No exercise form found on this page'});

    function cleanSupportText(el) {
        const clone = el.cloneNode(true);
        clone.querySelectorAll('a.open-popup, a.close-support-panel, script, style').forEach(n => n.remove());
        return (clone.innerText || '').replace(/\n{3,}/g, '\n\n').trim();
    }

    function extractImgs(el) {
        return Array.from(el.querySelectorAll('img'))
            .filter(img => img.src && !img.src.startsWith('data:image/svg'))
            .map(img => ({src: img.src, alt: img.alt || ''}));
    }

    function extractCard(card) {
        const numEl = card.querySelector('.card-body > div:first-child');
        const number = numEl ? (numEl.innerText || '').trim().replace(/\.$/, '') : '';
        const instrEl = card.querySelector('.instructions');
        const promptText = instrEl ? (instrEl.innerText || '').trim() : '';
        const labels = Array.from(card.querySelectorAll('.answer-label'));
        const options = labels.map(lbl => {
            const letterEl = lbl.querySelector('.rep-checkbox');
            const letter = letterEl ? (letterEl.innerText || '').trim() : '';
            const clone = lbl.cloneNode(true);
            clone.querySelectorAll('.rep-checkbox').forEach(n => n.remove());
            const text = (clone.innerText || '').trim();
            return {
                letter,
                text,
                fieldid: lbl.getAttribute('data-fieldid') || '',
                questionid: lbl.getAttribute('data-questionid') || '',
                answernb: lbl.getAttribute('data-answernb') || '',
            };
        });
        const qid = options[0]?.questionid || card.id || number;
        const hiddenInput = qid ? document.getElementById(`answers_${qid}_answer`) : null;
        return {
            card_id: card.id || '',
            question_id: String(qid),
            number,
            prompt: promptText,
            current_value: hiddenInput ? hiddenInput.value : '',
            options,
        };
    }

    // Walk the full document rather than form.children: malformed HTML inside a passage
    // can close <form> or .question early, leaving later questions as siblings outside it.
    const groups = [];
    const seenQids = new Set();
    let currentSupport = null;

    for (const el of Array.from(document.querySelectorAll('.support-text, .card'))) {
        if (getComputedStyle(el).display === 'none') continue;
        if (el.classList.contains('support-text')) {
            if (el.id && el.id.startsWith('support-text-fixed_pane')) continue;
            if (currentSupport && currentSupport.questions.length > 0) {
                groups.push(currentSupport);
            }
            currentSupport = {
                support_id: el.id || `group_${groups.length + 1}`,
                passage_text: cleanSupportText(el),
                images: extractImgs(el),
                questions: [],
            };
        } else if (el.classList.contains('card')) {
            const q = extractCard(el);
            if (q.options.length === 0 || seenQids.has(q.question_id)) continue;
            seenQids.add(q.question_id);
            if (!currentSupport) {
                currentSupport = {
                    support_id: `standalone_${groups.length + 1}`,
                    passage_text: '',
                    images: [],
                    questions: [],
                };
            }
            currentSupport.questions.push(q);
        }
    }
    if (currentSupport && currentSupport.questions.length > 0) {
        groups.push(currentSupport);
    }

    const submitBtn = document.querySelector('#select, input[type="submit"], button[type="submit"]');
    return JSON.stringify({
        url: location.href,
        groupCount: groups.length,
        questionCount: groups.reduce((acc, g) => acc + g.questions.length, 0),
        hasSubmit: Boolean(submitBtn),
        groups,
    });
})()"""


def fetch_image_part(url: str) -> types.Part | None:
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
            ctype = resp.headers.get_content_type()
            if not ctype or not ctype.startswith("image/"):
                guessed, _ = mimetypes.guess_type(url)
                ctype = guessed or "image/png"
            return types.Part.from_bytes(data=data, mime_type=ctype)
    except Exception as exc:
        print(f"  [!] Could not fetch passage image {url}: {exc}", flush=True)
        return None


def solve_group_with_gemini(
    client: genai.Client,
    group: dict[str, Any],
    models: list[str],
) -> tuple[list[QuestionDecision], str]:
    prompt_parts: list[Any] = []

    header = (
        "You are an expert English reading comprehension specialist solving a timed TOEIC Part 7 exercise.\n"
        "Read the ENTIRE passage (including ALL attached images carefully: dates, times, names, footnotes, prices, tables, emails, notices) "
        "before choosing the single best answer (A, B, C, or D) for every question.\n"
        "For each question, quote or cite the exact deciding evidence in `evidence`, then output `chosen_letter`.\n"
        "Return an entry for EVERY question_id listed below — do not skip any question.\n\n"
    )
    passage = group.get("passage_text", "").strip()
    if passage:
        header += f"=== READING PASSAGE TEXT ===\n{passage}\n=== END PASSAGE TEXT ===\n\n"
    if group.get("images"):
        header += f"(Note: {len(group['images'])} passage image(s) are attached below — read EVERY word and detail in the image(s)!)\n\n"

    q_lines = ["=== QUESTIONS ==="]
    for q in group["questions"]:
        q_lines.append(f"\nQuestion {q['number']} (question_id=\"{q['question_id']}\"): {q['prompt']}")
        for opt in q["options"]:
            q_lines.append(f"  {opt['letter']}. {opt['text']}")
    header += "\n".join(q_lines)

    prompt_parts.append(header)
    for img in group.get("images", []):
        part = fetch_image_part(img["src"])
        if part is not None:
            prompt_parts.append(part)

    is_standalone = not passage and not group.get("images")
    thinking_lvl = "LOW" if is_standalone else "HIGH"
    last_err = ""
    for attempt in range(5):
        if attempt > 0:
            wait_s = min(30, 4 * (2 ** (attempt - 1))) + random.uniform(0.5, 2.5)
            print(f"  [*] All models busy; waiting {wait_s:.1f}s before retry round {attempt + 1}/5...", flush=True)
            time.sleep(wait_s)
        for model_name in models:
            try:
                cfg_kwargs: dict[str, Any] = {
                    "response_mime_type": "application/json",
                    "response_schema": GroupAnswers,
                    "temperature": 0.0,
                }
                if model_name.startswith("gemini-3") or model_name.startswith("gemini-4"):
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_lvl)

                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt_parts,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                parsed = GroupAnswers.model_validate_json(resp.text)
                return parsed.answers, model_name
            except Exception as exc:
                last_err = f"{model_name}: {exc}"
                msg = str(exc).lower()
                if any(k in msg for k in ("503", "unavailable", "429", "resource_exhausted", "quota", "404", "not_found")):
                    print(f"  [!] {model_name} unavailable/busy, trying next model...", flush=True)
                    continue
                print(f"  [!] {model_name} error ({str(exc)[:100]}), trying next model...", flush=True)
                continue

    raise RuntimeError(f"All models failed for group {group.get('support_id')}: {last_err}")


async def solve_attached_page(
    target_url_part: str,
    *,
    submit: bool = False,
    model_override: str | None = None,
) -> None:
    load_dotenv(ENV_FILE)
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(f"GOOGLE_API_KEY is not set in {ENV_FILE}")

    from browser_use import Browser

    print("[*] Attaching to your open Google Chrome (page-locked mode)...", flush=True)
    browser = Browser("chrome", keep_alive=True)
    await asyncio.wait_for(browser.start(), timeout=20)
    cdp = browser._cdp()

    targets = cdp("Target.getTargets").get("targetInfos", [])
    pages = [t for t in targets if t.get("type") == "page"]
    matches = [t for t in pages if target_url_part.lower() in str(t.get("url", "")).lower()]
    if not matches:
        raise RuntimeError(f"No open Chrome tab matches '{target_url_part}'.")

    target = matches[0]
    target_id = target["targetId"]
    target_url = target["url"]
    cdp("Target.activateTarget", targetId=target_id)
    sid = cdp("Target.attachToTarget", targetId=target_id, flatten=True)["sessionId"]
    print(f"[*] Locked strictly to tab: {target_url}", flush=True)

    raw = cdp("Runtime.evaluate", sid, expression=EXTRACT_JS, returnByValue=True)
    data = json.loads(raw["result"]["value"])
    if "error" in data:
        raise RuntimeError(data["error"])

    groups = data["groups"]
    total_q = data["questionCount"]
    print(f"[*] Extracted {len(groups)} passage group(s), {total_q} total question(s).\n", flush=True)

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000))
    models = [model_override] if model_override else list(MODEL_CANDIDATES)
    # Keep working model at the front once found
    active_models = list(models)

    all_selections: list[dict[str, str]] = []
    started = time.monotonic()

    for idx, grp in enumerate(groups, start=1):
        q_nums = [q["number"] for q in grp["questions"]]
        img_note = f" + {len(grp['images'])} image(s)" if grp.get("images") else ""
        print(
            f"[Group {idx}/{len(groups)}] Solving Q{q_nums[0]}-Q{q_nums[-1]} "
            f"({len(grp['passage_text'])} chars{img_note})...",
            flush=True,
        )
        try:
            decisions, used_model = solve_group_with_gemini(client, grp, active_models)
        except Exception as exc:
            print(f"  [!] Group {idx} failed after retries ({str(exc)[:100]}); skipping.", flush=True)
            continue
        if used_model in active_models and active_models[0] != used_model:
            active_models.remove(used_model)
            active_models.insert(0, used_model)

        by_qid = {d.question_id: d for d in decisions}
        for q in grp["questions"]:
            dec = by_qid.get(q["question_id"])
            if not dec:
                # Fallback match by question number if model used number
                dec = by_qid.get(q["number"])
            if not dec:
                print(f"  [!] Missing decision for Q{q['number']} (id={q['question_id']})", flush=True)
                continue
            chosen_opt = next((o for o in q["options"] if o["letter"].upper() == dec.chosen_letter.upper()), None)
            if not chosen_opt:
                print(f"  [!] Option {dec.chosen_letter} not found for Q{q['number']}", flush=True)
                continue

            # Click the exact answer-label element in the locked tab and verify hidden input updated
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
            cres = cdp("Runtime.evaluate", sid, expression=click_js, returnByValue=True)
            cval = json.loads(cres["result"]["value"])
            status = "OK" if cval.get("ok") else f"ERR:{cval}"
            print(
                f"  Q{q['number']:>2} -> {dec.chosen_letter} [{status}] | {dec.evidence[:75]}",
                flush=True,
            )
            all_selections.append(
                {
                    "number": q["number"],
                    "question_id": q["question_id"],
                    "letter": dec.chosen_letter,
                    "answernb": chosen_opt["answernb"],
                }
            )

    # Final DOM verification BEFORE submit
    verify_js = r"""(() => {
        const inputs = Array.from(document.querySelectorAll('input[id^="answers_"][id$="_answer"]'));
        const unanswered = inputs.filter(i => !i.value || i.value === '0').map(i => i.id);
        return JSON.stringify({total: inputs.length, answered: inputs.length - unanswered.length, unanswered, url: location.href});
    })()"""
    vres = json.loads(cdp("Runtime.evaluate", sid, expression=verify_js, returnByValue=True)["result"]["value"])
    elapsed = time.monotonic() - started
    print(
        f"\n[*] Verification: {vres['answered']}/{vres['total']} answered "
        f"(unanswered: {len(vres['unanswered'])}) in {elapsed:.1f}s.",
        flush=True,
    )
    print(f"[*] Current URL still locked at: {vres['url']}", flush=True)

    if submit:
        if vres["unanswered"]:
            print(f"[!] Warning: {len(vres['unanswered'])} unanswered inputs: {vres['unanswered']}", flush=True)
        print("[*] Clicking Validate/Submit button...", flush=True)
        submit_js = r"""(() => {
            const btn = document.querySelector('#select, input[type="submit"], button[type="submit"]');
            if (!btn) return JSON.stringify({ok: false, reason: 'submit_not_found'});
            btn.scrollIntoView({block: 'center'});
            btn.click();
            return JSON.stringify({ok: true, text: btn.value || btn.innerText || ''});
        })()"""
        sres = json.loads(cdp("Runtime.evaluate", sid, expression=submit_js, returnByValue=True)["result"]["value"])
        print(f"[*] Submit click result: {sres}", flush=True)

        # Wait briefly for results page to load and read score
        await asyncio.sleep(5)
        score_js = r"""(() => {
            const text = (document.body.innerText || '').trim();
            const pct = text.match(/\b\d{1,3}%\b/);
            const lines = text.split('\n').map(l => l.trim()).filter(Boolean).filter(l => /%|right|wrong|without|score|summary/i.test(l));
            return JSON.stringify({url: location.href, pct: pct ? pct[0] : null, summaryLines: lines.slice(0, 12)});
        })()"""
        score_res = json.loads(cdp("Runtime.evaluate", sid, expression=score_js, returnByValue=True)["result"]["value"])
        print("\n================ SCORE SUMMARY ================", flush=True)
        print(f"URL: {score_res['url']}", flush=True)
        for line in score_res.get("summaryLines", []):
            print(f"  {line}", flush=True)
        print("===============================================\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Page-locked high-accuracy quiz solver for Chrome tabs.")
    parser.add_argument("--match", required=True, help="Substring of the target Chrome tab URL (e.g. id=22435707).")
    parser.add_argument("--submit", action="store_true", help="Click Validate/Submit after verifying all answers.")
    parser.add_argument("--model", help="Optional Gemini model override.")
    args = parser.parse_args()
    asyncio.run(solve_attached_page(args.match, submit=args.submit, model_override=args.model))


if __name__ == "__main__":
    main()