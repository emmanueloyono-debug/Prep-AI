"""High-accuracy, page-locked listening comprehension solver for attached Chrome tabs.

Design goals:
- Strictly locked to the exact target Chrome tab (zero navigation, cannot leave the page).
- Extracts audio clips (HTML5 <audio>, custom player attributes, inline audio URLs, or
  loaded audio resources), images (e.g. TOEIC Part 1 photos or Part 3/4 graphics), and
  linked questions in clean groups.
- Fetches audio and images directly inside the authenticated Chrome tab so logged-in
  cookies and blob: URLs work automatically (with automatic File API upload for >18 MB audio).
- Sends audio + images + questions natively to Google Gemini with structured JSON output
  and evidence-grounded reasoning.
- Clicks each selected option in the DOM, verifies 100% answered, and optionally submits.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import os
import random
import sys
import tempfile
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
INTERNAL_PREFIXES = ("chrome://", "chrome-extension://", "devtools://", "about:", "edge://")
INLINE_AUDIO_LIMIT_BYTES = 18 * 1024 * 1024  # 18 MB safe inline threshold

# Audio-capable Gemini models (ordered by quality/availability on free tier)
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
        description=(
            "Short exact spoken quote from the audio (and visual detail if an image is attached) "
            "that proves the answer."
        )
    )
    chosen_letter: Literal["A", "B", "C", "D"] = Field(
        description="Single best answer letter chosen from the question's available options."
    )


class GroupAnswers(BaseModel):
    answers: list[QuestionDecision]


EXTRACT_LISTENING_JS = r"""(() => {
    const form = document.querySelector('.question form') || document.querySelector('form') || document.body;
    if (!form) return JSON.stringify({error: 'No exercise form found on this page'});

    const AUDIO_EXT_RE = /\.(mp3|wav|m4a|ogg|oga|aac|flac|opus|webm)(\?|#|$)/i;
    const AUDIO_URL_IN_TEXT_RE = /(?:https?:\/\/[^\s"'<>\\]+|\/[^\s"'<>\\]+)\.(?:mp3|wav|m4a|ogg|oga|aac|flac|opus|webm)(?:\?[^\s"'<>\\]*)?/gi;

    function resolveUrl(raw) {
        if (!raw) return '';
        const trimmed = String(raw).trim();
        if (!trimmed || trimmed.startsWith('javascript:')) return '';
        try {
            return new URL(trimmed, location.href).href;
        } catch {
            return trimmed;
        }
    }

    function looksLikeAudioUrl(url) {
        if (!url) return false;
        return (
            AUDIO_EXT_RE.test(url) ||
            url.startsWith('blob:') ||
            url.startsWith('data:audio/') ||
            /\/(audio|sound|listening|track|media)\b/i.test(url)
        );
    }

    function dedupeUrls(list) {
        const seen = new Set();
        const out = [];
        for (const item of list) {
            const url = resolveUrl(typeof item === 'string' ? item : item.src);
            if (!url || seen.has(url)) continue;
            seen.add(url);
            out.push({src: url, type: (typeof item === 'object' && item.type) ? item.type : ''});
        }
        return out;
    }

    function extractAudioFromElement(el) {
        if (!el) return [];
        const found = [];

        // 1. Standard <audio> and <source> elements
        for (const audio of el.querySelectorAll('audio')) {
            if (audio.currentSrc) found.push({src: audio.currentSrc, type: ''});
            if (audio.getAttribute('src')) found.push({src: audio.getAttribute('src'), type: ''});
            for (const srcEl of audio.querySelectorAll('source')) {
                if (srcEl.getAttribute('src')) {
                    found.push({src: srcEl.getAttribute('src'), type: srcEl.getAttribute('type') || ''});
                }
            }
        }

        // 2. Data attributes used by custom audio players (Howler, Plyr, jPlayer, SoundManager, etc.)
        const dataAttrs = [
            'data-audio', 'data-audio-src', 'data-mp3', 'data-src', 'data-url',
            'data-file', 'data-sound', 'data-track', 'data-media', 'data-href'
        ];
        for (const node of el.querySelectorAll('*')) {
            for (const attr of dataAttrs) {
                const val = node.getAttribute(attr);
                if (val && looksLikeAudioUrl(val)) {
                    found.push({src: val, type: ''});
                }
            }
        }

        // 3. Direct links to audio files
        for (const a of el.querySelectorAll('a[href]')) {
            const href = a.getAttribute('href');
            if (href && AUDIO_EXT_RE.test(href)) {
                found.push({src: href, type: ''});
            }
        }

        // 4. Inline scripts referencing audio file URLs inside this container
        for (const script of el.querySelectorAll('script')) {
            const txt = script.textContent || '';
            const matches = txt.match(AUDIO_URL_IN_TEXT_RE) || [];
            for (const m of matches) {
                found.push({src: m, type: ''});
            }
        }

        return dedupeUrls(found);
    }

    function cleanSupportText(el) {
        const clone = el.cloneNode(true);
        clone.querySelectorAll('a.open-popup, a.close-support-panel, script, style, audio').forEach(n => n.remove());
        return (clone.innerText || '').replace(/\n{3,}/g, '\n\n').trim();
    }

    function extractImgs(el) {
        const seen = new Set();
        const out = [];
        for (const img of el.querySelectorAll('img')) {
            const src = img.currentSrc || img.src || '';
            if (!src || src.startsWith('data:image/svg') || seen.has(src)) continue;
            // Skip tiny UI icons (play/pause/speaker buttons)
            const w = img.naturalWidth || img.width || 0;
            const h = img.naturalHeight || img.height || 0;
            if (w > 0 && h > 0 && w <= 48 && h <= 48) continue;
            seen.add(src);
            out.push({src, alt: img.alt || ''});
        }
        return out;
    }

    function extractCard(card) {
        const numEl = card.querySelector('.card-body > div:first-child');
        const number = numEl ? (numEl.innerText || '').trim().replace(/\.$/, '') : '';
        const instrEl = card.querySelector('.instructions');
        const promptText = instrEl ? (instrEl.innerText || '').trim() : '';

        let options = [];
        const labels = Array.from(card.querySelectorAll('.answer-label'));
        if (labels.length > 0) {
            options = labels.map((lbl, idx) => {
                const letterEl = lbl.querySelector('.rep-checkbox');
                const letter = letterEl
                    ? (letterEl.innerText || '').trim().toUpperCase()
                    : String.fromCharCode(65 + idx);
                const clone = lbl.cloneNode(true);
                clone.querySelectorAll('.rep-checkbox').forEach(n => n.remove());
                const text = (clone.innerText || '').trim();
                return {
                    kind: 'label',
                    letter,
                    text,
                    fieldid: lbl.getAttribute('data-fieldid') || '',
                    questionid: lbl.getAttribute('data-questionid') || '',
                    answernb: lbl.getAttribute('data-answernb') || '',
                    input_id: '',
                    input_name: '',
                    input_value: '',
                };
            });
        } else {
            // Fallback for standard radio-button quizzes
            const radios = Array.from(card.querySelectorAll('input[type="radio"]'));
            options = radios.map((inp, idx) => {
                const letter = String.fromCharCode(65 + idx);
                const lbl = inp.id ? card.querySelector(`label[for="${CSS.escape(inp.id)}"]`) : inp.closest('label');
                const text = lbl ? (lbl.innerText || '').trim() : (inp.value || '');
                return {
                    kind: 'radio',
                    letter,
                    text,
                    fieldid: '',
                    questionid: inp.name || '',
                    answernb: inp.value || String(idx + 1),
                    input_id: inp.id || '',
                    input_name: inp.name || '',
                    input_value: inp.value || '',
                };
            });
        }

        const qid = options[0]?.questionid || card.id || number;
        const hiddenInput = qid ? document.getElementById(`answers_${qid}_answer`) : null;
        return {
            card_id: card.id || '',
            question_id: String(qid),
            number,
            prompt: promptText,
            current_value: hiddenInput ? hiddenInput.value : '',
            audio: extractAudioFromElement(card),
            images: extractImgs(card),
            options,
        };
    }

    // Walk the full document in order so both wrapped cards (DIV.half_column > .card),
    // direct form children (FORM > .card), and cards pushed outside <form> by malformed HTML are found.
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
                audio: extractAudioFromElement(el),
                questions: [],
            };
        } else if (el.classList.contains('card')) {
            const q = extractCard(el);
            if (q.options.length === 0 || seenQids.has(q.question_id)) continue;
            seenQids.add(q.question_id);

            if (currentSupport) {
                currentSupport.questions.push(q);
            } else {
                // Standalone question card (e.g. TOEIC Part 1 / Part 2 where each question has its own audio)
                groups.push({
                    support_id: q.card_id || `listening_${groups.length + 1}`,
                    passage_text: '',
                    images: [],
                    audio: [],
                    questions: [q],
                });
            }
        }
    }
    if (currentSupport && currentSupport.questions.length > 0) {
        groups.push(currentSupport);
    }

    // Page-level audio fallback (e.g. a single master audio player outside form or loaded via JS)
    const pageAudio = dedupeUrls([
        ...extractAudioFromElement(document),
        ...(performance.getEntriesByType('resource') || [])
            .map(r => r.name)
            .filter(name => AUDIO_EXT_RE.test(name)),
    ]);

    const submitBtn = document.querySelector('#select, input[type="submit"], button[type="submit"]');
    return JSON.stringify({
        url: location.href,
        groupCount: groups.length,
        questionCount: groups.reduce((acc, g) => acc + g.questions.length, 0),
        hasSubmit: Boolean(submitBtn),
        pageAudio,
        groups,
    });
})()"""


def list_open_tabs(cdp: Any) -> list[dict[str, str]]:
    targets = cdp("Target.getTargets").get("targetInfos", [])
    tabs: list[dict[str, str]] = []
    for t in targets:
        if t.get("type") != "page":
            continue
        url = str(t.get("url") or "")
        if not url or url.startswith(INTERNAL_PREFIXES):
            continue
        tabs.append(
            {
                "targetId": str(t.get("targetId") or ""),
                "title": str(t.get("title") or "(untitled)").strip(),
                "url": url,
            }
        )
    return tabs


def pick_target_tab(cdp: Any, match_query: str | None) -> dict[str, str]:
    tabs = list_open_tabs(cdp)
    if not tabs:
        raise RuntimeError("No open web tabs found in Google Chrome.")

    if match_query:
        q = match_query.strip().lower()
        matches = [t for t in tabs if q in t["url"].lower() or q in t["title"].lower()]
        if not matches:
            raise RuntimeError(f"No open Chrome tab matches '{match_query}'.")
        return matches[0]

    if len(tabs) == 1:
        return tabs[0]

    if not sys.stdin.isatty():
        raise RuntimeError("Multiple Chrome tabs are open. Pass --match <url-substring> to choose one.")

    print("\nOpen tabs in your Google Chrome:")
    for i, t in enumerate(tabs, start=1):
        title = t["title"][:65] + ("..." if len(t["title"]) > 65 else "")
        short_url = t["url"][:75] + ("..." if len(t["url"]) > 75 else "")
        print(f"  [{i}] {title}")
        print(f"      {short_url}")

    while True:
        choice = input(f"\nWhich tab has the listening exercise? [1-{len(tabs)}]: ").strip()
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(tabs):
                return tabs[idx - 1]
        q = choice.lower()
        if q:
            matches = [t for t in tabs if q in t["title"].lower() or q in t["url"].lower()]
            if matches:
                return matches[0]
        print(f"Please enter a number between 1 and {len(tabs)} or part of the tab title/URL.")


def normalize_mime_type(mime_type: str, url_or_path: str, kind: Literal["audio", "image"]) -> str:
    cleaned = (mime_type or "").split(";")[0].strip().lower()
    if kind == "audio":
        if cleaned == "audio/mp3":
            return "audio/mpeg"
        if cleaned.startswith("audio/"):
            return cleaned
        guessed, _ = mimetypes.guess_type(url_or_path)
        if guessed and guessed.startswith("audio/"):
            return "audio/mpeg" if guessed == "audio/mp3" else guessed
        return "audio/mpeg"
    else:
        if cleaned.startswith("image/"):
            return cleaned
        guessed, _ = mimetypes.guess_type(url_or_path)
        if guessed and guessed.startswith("image/"):
            return guessed
        return "image/png"


def fetch_media_bytes_via_tab(
    cdp: Any,
    sid: str,
    url: str,
    kind: Literal["audio", "image"],
) -> tuple[bytes, str] | None:
    """Fetch audio/image bytes inside the attached Chrome tab (preserves cookies & blob: URLs)."""
    js = f"""(async () => {{
        try {{
            const res = await fetch({json.dumps(url)}, {{credentials: 'include'}});
            if (!res.ok) return JSON.stringify({{ok: false, status: res.status}});
            const buf = await res.arrayBuffer();
            const bytes = new Uint8Array(buf);
            let binary = '';
            const chunk = 0x8000;
            for (let i = 0; i < bytes.length; i += chunk) {{
                binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
            }}
            return JSON.stringify({{
                ok: true,
                mime: res.headers.get('content-type') || '',
                b64: btoa(binary),
            }});
        }} catch (e) {{
            return JSON.stringify({{ok: false, error: String(e)}});
        }}
    }})()"""
    try:
        eval_res = cdp(
            "Runtime.evaluate",
            sid,
            expression=js,
            returnByValue=True,
            awaitPromise=True,
        )
        payload = json.loads(eval_res["result"]["value"])
        if payload.get("ok") and payload.get("b64"):
            data = base64.b64decode(payload["b64"])
            mime = normalize_mime_type(payload.get("mime", ""), url, kind)
            return data, mime
    except Exception:
        pass

    # Fallback: direct Python HTTP fetch (useful if CDN blocks browser CORS fetch)
    if url.startswith(("http://", "https://")):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                mime = normalize_mime_type(resp.headers.get_content_type() or "", url, kind)
                return data, mime
        except Exception as exc:
            print(f"  [!] Could not fetch {kind} {url}: {exc}", flush=True)
            return None

    print(f"  [!] Could not fetch {kind} {url} inside Chrome tab.", flush=True)
    return None


def load_local_or_url_audio(
    cdp: Any,
    sid: str,
    audio_source: str,
) -> tuple[bytes, str] | None:
    p = Path(audio_source)
    if p.is_file():
        mime = normalize_mime_type("", str(p), "audio")
        return p.read_bytes(), mime
    return fetch_media_bytes_via_tab(cdp, sid, audio_source, "audio")


def build_audio_gemini_input(
    client: genai.Client,
    data: bytes,
    mime_type: str,
) -> tuple[Any, str | None]:
    """Return (content_item, uploaded_file_name_to_cleanup)."""
    if len(data) <= INLINE_AUDIO_LIMIT_BYTES:
        return types.Part.from_bytes(data=data, mime_type=mime_type), None

    ext = mimetypes.guess_extension(mime_type) or ".mp3"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        uploaded = client.files.upload(file=tmp_path)
        return uploaded, uploaded.name
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def try_trigger_play_for_audio(cdp: Any, sid: str) -> list[dict[str, str]]:
    """If audio is lazy-loaded only on Play, mute audio elements, click Play, and inspect URLs."""
    js = r"""(async () => {
        const AUDIO_EXT_RE = /\.(mp3|wav|m4a|ogg|oga|aac|flac|opus|webm)(\?|#|$)/i;
        document.querySelectorAll('audio, video').forEach(m => { m.muted = true; });
        const playBtn = document.querySelector(
            '.jp-play, .plyr__control[data-plyr="play"], button[aria-label*="play" i], ' +
            '[class*="play-btn" i], [class*="btn-play" i], .audio-play, .fa-play'
        );
        if (playBtn) {
            playBtn.click();
            await new Promise(r => setTimeout(r, 1200));
        }
        const found = [];
        for (const a of document.querySelectorAll('audio')) {
            if (a.currentSrc) found.push({src: a.currentSrc, type: ''});
            if (a.src) found.push({src: a.src, type: ''});
            a.pause();
        }
        for (const r of (performance.getEntriesByType('resource') || [])) {
            if (AUDIO_EXT_RE.test(r.name)) found.push({src: r.name, type: ''});
        }
        const seen = new Set();
        return JSON.stringify(found.filter(x => x.src && !seen.has(x.src) && seen.add(x.src)));
    })()"""
    try:
        res = cdp("Runtime.evaluate", sid, expression=js, returnByValue=True, awaitPromise=True)
        return json.loads(res["result"]["value"])
    except Exception:
        return []


def dedupe_audio_formats(audio_list: list[dict[str, str]]) -> list[dict[str, str]]:
    """Prefer .mp3 over duplicate .aac for the same audio stem to halve upload size."""
    by_stem: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for item in audio_list:
        src = item.get("src", "")
        if not src:
            continue
        base = src.split("?")[0].split("#")[0]
        stem, ext = os.path.splitext(base)
        if stem not in by_stem:
            by_stem[stem] = item
            order.append(stem)
        elif ext.lower() == ".mp3":
            by_stem[stem] = item
    return [by_stem[s] for s in order]


def solve_listening_group_with_gemini(
    client: genai.Client,
    group: dict[str, Any],
    audio_items: list[tuple[str, bytes, str]],
    image_items: list[tuple[str, bytes, str]],
    models: list[str],
    thinking_level: str | None = None,
) -> tuple[list[QuestionDecision], str]:
    prompt_parts: list[Any] = []
    uploaded_names: list[str] = []

    has_blank_options = any(
        all(not (opt.get("text") or "").strip() for opt in q["options"])
        for q in group["questions"]
    )

    header = (
        "You are an expert English listening comprehension specialist solving a timed listening exercise "
        "(such as TOEIC Listening Parts 1, 2, 3, or 4).\n"
        "Listen CAREFULLY to the ENTIRE attached audio clip(s) from start to finish.\n"
        "- Pay close attention to speaker roles, exact numbers/times/dates, self-corrections "
        "('Actually...', 'Wait, let's...'), implied meaning, and tone.\n"
    )
    if image_items:
        header += (
            f"- {len(image_items)} image(s) are also attached (photograph, chart, schedule, map, or form). "
            "Combine what you HEAR in the audio with what you SEE in the image(s).\n"
        )
    if has_blank_options:
        header += (
            "- Some questions show only letters (A, B, C, or D) with no printed option text because the "
            "options themselves are SPOKEN in the audio. Listen for each spoken option (A), (B), (C), (D) "
            "and pick the single best letter.\n"
        )
    header += (
        "- Only choose from the available option letters listed for each question (e.g. if only A, B, C are "
        "listed, NEVER choose D).\n"
        "- In `evidence`, quote the exact deciding spoken phrase from the audio (and visual detail if relevant).\n"
        "- Return an entry for EVERY question_id listed below — do not skip any question.\n\n"
    )

    passage = group.get("passage_text", "").strip()
    if passage:
        header += f"=== ON-SCREEN CONTEXT / INSTRUCTIONS ===\n{passage}\n=== END CONTEXT ===\n\n"

    q_lines = ["=== QUESTIONS ==="]
    for q in group["questions"]:
        letters = "/".join(opt["letter"] for opt in q["options"])
        prompt_text = q["prompt"] or "(Listen to the audio for the question/statements)"
        q_lines.append(
            f'\nQuestion {q["number"]} (question_id="{q["question_id"]}", valid choices: {letters}): {prompt_text}'
        )
        for opt in q["options"]:
            opt_text = opt["text"] if opt["text"] else "(spoken in audio)"
            q_lines.append(f"  {opt['letter']}. {opt_text}")
    header += "\n".join(q_lines)

    prompt_parts.append(header)

    try:
        for _, data, mime in audio_items:
            item, uploaded_name = build_audio_gemini_input(client, data, mime)
            prompt_parts.append(item)
            if uploaded_name:
                uploaded_names.append(uploaded_name)

        for _, data, mime in image_items:
            prompt_parts.append(types.Part.from_bytes(data=data, mime_type=mime))

        effective_thinking = thinking_level or (
            "LOW" if len(group.get("questions", [])) == 1 and not group.get("passage_text") else "HIGH"
        )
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
                        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=effective_thinking)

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
                    if any(
                        k in msg
                        for k in ("503", "unavailable", "429", "resource_exhausted", "quota", "404", "not_found")
                    ):
                        print(f"  [!] {model_name} unavailable/busy, trying next model...", flush=True)
                        continue
                    print(f"  [!] {model_name} error ({str(exc)[:120]}), trying next model...", flush=True)
                    continue

        raise RuntimeError(f"All models failed for group {group.get('support_id')}: {last_err}")
    finally:
        for name in uploaded_names:
            try:
                client.files.delete(name=name)
            except Exception:
                pass


def split_per_card_audio_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """If individual cards inside a group each have their own audio (e.g. TOEIC Part 1/2),
    split them into 1-question groups so Gemini matches each audio clip to its exact question."""
    normalized: list[dict[str, Any]] = []
    for grp in groups:
        questions = grp.get("questions", [])
        if not grp.get("audio") and len(questions) > 1 and any(q.get("audio") for q in questions):
            for q in questions:
                normalized.append(
                    {
                        "support_id": f"{grp.get('support_id', 'q')}_{q['number'] or q['question_id']}",
                        "passage_text": grp.get("passage_text", ""),
                        "images": list(grp.get("images", [])) + list(q.get("images", [])),
                        "audio": list(q.get("audio", [])),
                        "questions": [q],
                    }
                )
        else:
            merged_imgs = list(grp.get("images", []))
            seen_img = {img["src"] for img in merged_imgs}
            merged_audio = list(grp.get("audio", []))
            seen_aud = {a["src"] for a in merged_audio}
            for q in questions:
                for img in q.get("images", []):
                    if img["src"] not in seen_img:
                        seen_img.add(img["src"])
                        merged_imgs.append(img)
                for aud in q.get("audio", []):
                    if aud["src"] not in seen_aud:
                        seen_aud.add(aud["src"])
                        merged_audio.append(aud)
            normalized.append(
                {
                    "support_id": grp.get("support_id", "group"),
                    "passage_text": grp.get("passage_text", ""),
                    "images": merged_imgs,
                    "audio": merged_audio,
                    "questions": questions,
                }
            )
    return normalized


def click_option_in_tab(cdp: Any, sid: str, q: dict[str, Any], chosen_opt: dict[str, Any]) -> dict[str, Any]:
    if chosen_opt.get("kind") == "radio":
        input_id = chosen_opt.get("input_id", "")
        input_name = chosen_opt.get("input_name", "")
        input_value = chosen_opt.get("input_value", "")
        click_js = f"""(() => {{
            let el = {json.dumps(input_id)} ? document.getElementById({json.dumps(input_id)}) : null;
            if (!el && {json.dumps(input_name)}) {{
                el = document.querySelector(
                    'input[type="radio"][name=' + JSON.stringify({json.dumps(input_name)}) +
                    '][value=' + JSON.stringify({json.dumps(input_value)}) + ']'
                );
            }}
            if (!el) return JSON.stringify({{ok: false, reason: 'radio_not_found'}});
            el.scrollIntoView({{block: 'center'}});
            el.click();
            el.checked = true;
            el.dispatchEvent(new Event('change', {{bubbles: true}}));
            return JSON.stringify({{ok: true, value: el.value || 'checked'}});
        }})()"""
    else:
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
    return json.loads(cres["result"]["value"])


async def solve_listening_page(
    target_url_part: str | None,
    *,
    audio_override: str | None = None,
    submit: bool = False,
    model_override: str | None = None,
    concurrency: int = 2,
    thinking_level: str | None = None,
) -> None:
    load_dotenv(ENV_FILE)
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(f"GOOGLE_API_KEY is not set in {ENV_FILE}")

    from browser_use import Browser

    print("[*] Attaching to your open Google Chrome (page-locked listening mode)...", flush=True)
    browser = Browser("chrome", keep_alive=True)
    await asyncio.wait_for(browser.start(), timeout=20)
    cdp = browser._cdp()

    target = pick_target_tab(cdp, target_url_part)
    target_id = target["targetId"]
    target_url = target["url"]
    cdp("Target.activateTarget", targetId=target_id)
    sid = cdp("Target.attachToTarget", targetId=target_id, flatten=True)["sessionId"]
    print(f"[*] Locked strictly to tab: {target_url}", flush=True)

    raw = cdp("Runtime.evaluate", sid, expression=EXTRACT_LISTENING_JS, returnByValue=True)
    data = json.loads(raw["result"]["value"])
    if "error" in data:
        raise RuntimeError(data["error"])

    groups = split_per_card_audio_groups(data["groups"])
    page_audio: list[dict[str, str]] = data.get("pageAudio", [])
    total_q = sum(len(g["questions"]) for g in groups)

    # If no audio was found anywhere on the page and no --audio override was passed, try triggering Play muted
    has_any_audio = bool(audio_override) or bool(page_audio) or any(g.get("audio") for g in groups)
    if not has_any_audio:
        print("[*] No static audio URL found in DOM; probing audio player (muted)...", flush=True)
        discovered = try_trigger_play_for_audio(cdp, sid)
        if discovered:
            page_audio = discovered
            has_any_audio = True
            print(f"[*] Discovered {len(discovered)} audio track(s) from player.", flush=True)

    if not has_any_audio:
        raise RuntimeError(
            "No audio track could be detected on this page.\n"
            "Tip: You can pass a local audio file or direct audio URL manually with:\n"
            "  listen.bat --match \"<url-part>\" --audio \"path/to/track.mp3\""
        )

    print(
        f"[*] Extracted {len(groups)} listening group(s), {total_q} total question(s) "
        f"(page-level audio tracks: {len(page_audio)}).\n",
        flush=True,
    )

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120000))
    models = [model_override] if model_override else list(MODEL_CANDIDATES)
    active_models = list(models)

    # Cache fetched media so a shared page-level audio track is only downloaded once
    media_cache: dict[tuple[str, str], tuple[bytes, str] | None] = {}

    def get_media(url: str, kind: Literal["audio", "image"]) -> tuple[bytes, str] | None:
        key = (kind, url)
        if key not in media_cache:
            if kind == "audio":
                media_cache[key] = load_local_or_url_audio(cdp, sid, url)
            else:
                media_cache[key] = fetch_media_bytes_via_tab(cdp, sid, url, "image")
        return media_cache[key]

    started = time.monotonic()

    # Pre-fetch & deduplicate media for all groups sequentially over CDP
    prepared: list[tuple[int, dict[str, Any], list[tuple[str, bytes, str]], list[tuple[str, bytes, str]]]] = []
    for idx, grp in enumerate(groups, start=1):
        q_nums = [q["number"] or q["question_id"] for q in grp["questions"]]
        if audio_override:
            audio_sources = [audio_override]
        else:
            raw_audio = grp.get("audio", []) or page_audio
            audio_sources = [a["src"] for a in dedupe_audio_formats(raw_audio)]

        audio_items: list[tuple[str, bytes, str]] = []
        for src in audio_sources:
            fetched = get_media(src, "audio")
            if fetched is not None:
                audio_items.append((src, fetched[0], fetched[1]))

        image_items: list[tuple[str, bytes, str]] = []
        for img in grp.get("images", []):
            fetched = get_media(img["src"], "image")
            if fetched is not None:
                image_items.append((img["src"], fetched[0], fetched[1]))

        if not audio_items:
            print(f"[Group {idx}/{len(groups)}] Skipping Q{q_nums[0]}-Q{q_nums[-1]}: failed to download audio.", flush=True)
            continue

        total_kb = sum(len(d) for _, d, _ in audio_items) / 1024
        img_note = f" + {len(image_items)} image(s)" if image_items else ""
        q_label = f"Q{q_nums[0]}" if len(q_nums) == 1 else f"Q{q_nums[0]}-Q{q_nums[-1]}"
        print(
            f"[Group {idx}/{len(groups)}] Queued {q_label} "
            f"({len(audio_items)} audio, {total_kb:.0f} KB{img_note})",
            flush=True,
        )
        prepared.append((idx, grp, audio_items, image_items))

    # Solve groups concurrently across up to `concurrency` workers
    sem = asyncio.Semaphore(max(1, concurrency))
    print(f"\n[*] Solving {len(prepared)} listening group(s) with concurrency={max(1, concurrency)}...\n", flush=True)

    async def solve_one(
        item: tuple[int, dict[str, Any], list[tuple[str, bytes, str]], list[tuple[str, bytes, str]]]
    ) -> tuple[int, dict[str, Any], list[QuestionDecision], str]:
        idx, grp, audio_items, image_items = item
        async with sem:
            decisions, used_model = await asyncio.to_thread(
                solve_listening_group_with_gemini,
                client,
                grp,
                audio_items,
                image_items,
                list(active_models),
                thinking_level,
            )
            return idx, grp, decisions, used_model

    solved_items = await asyncio.gather(*(solve_one(item) for item in prepared))
    solved_items.sort(key=lambda x: x[0])

    for idx, grp, decisions, used_model in solved_items:
        by_qid = {d.question_id: d for d in decisions}
        for q in grp["questions"]:
            dec = by_qid.get(q["question_id"]) or by_qid.get(q["number"])
            if not dec:
                print(f"  [!] Missing decision for Q{q['number']} (id={q['question_id']})", flush=True)
                continue
            chosen_opt = next((o for o in q["options"] if o["letter"].upper() == dec.chosen_letter.upper()), None)
            if not chosen_opt:
                print(f"  [!] Option {dec.chosen_letter} not found for Q{q['number']}", flush=True)
                continue

            cval = click_option_in_tab(cdp, sid, q, chosen_opt)
            status = "OK" if cval.get("ok") else f"ERR:{cval}"
            print(
                f"  Q{q['number']:>2} -> {dec.chosen_letter} [{status}] ({used_model}) | {dec.evidence[:70]}",
                flush=True,
            )

    # Final DOM verification BEFORE submit
    verify_js = r"""(() => {
        const hiddenInputs = Array.from(document.querySelectorAll('input[id^="answers_"][id$="_answer"]'));
        if (hiddenInputs.length > 0) {
            const unanswered = hiddenInputs.filter(i => !i.value || i.value === '0').map(i => i.id);
            return JSON.stringify({
                total: hiddenInputs.length,
                answered: hiddenInputs.length - unanswered.length,
                unanswered,
                url: location.href,
            });
        }
        const radioNames = [...new Set(Array.from(document.querySelectorAll('input[type="radio"]')).map(r => r.name).filter(Boolean))];
        const unanswered = radioNames.filter(n => !document.querySelector(`input[type="radio"][name="${CSS.escape(n)}"]:checked`));
        return JSON.stringify({
            total: radioNames.length,
            answered: radioNames.length - unanswered.length,
            unanswered,
            url: location.href,
        });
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
    parser = argparse.ArgumentParser(
        description="Page-locked listening comprehension solver for attached Chrome tabs."
    )
    parser.add_argument(
        "--match",
        help="Substring of the target Chrome tab URL or title (optional: opens tab picker if omitted).",
    )
    parser.add_argument(
        "--audio",
        help="Optional local audio file path or direct audio URL to use instead of auto-detecting from the page.",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Click Validate/Submit after verifying all answers.",
    )
    parser.add_argument(
        "--model",
        help="Optional audio-capable Gemini model override.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Number of listening groups to solve in parallel (default: 2).",
    )
    parser.add_argument(
        "--thinking",
        choices=["LOW", "MEDIUM", "HIGH"],
        default=None,
        help="Override Gemini thinking level (default: LOW for 1-question clips, HIGH for multi-question).",
    )
    args = parser.parse_args()
    asyncio.run(
        solve_listening_page(
            args.match,
            audio_override=args.audio,
            submit=args.submit,
            model_override=args.model,
            concurrency=args.concurrency,
            thinking_level=args.thinking,
        )
    )


if __name__ == "__main__":
    main()
