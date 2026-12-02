"""Shared multi-key & multi-provider (Google Gemini + Groq) router for Prep-AI.

Supports:
- Multiple Google API keys in .env (including duplicate GOOGLE_API_KEY= lines,
  GOOGLE_API_KEY_1/2, GEMINI_API_KEY*, or comma-separated GOOGLE_API_KEYS).
- Groq API keys (GROQ_API_KEY, Groq_API_KEY, GROQ_API_KEY_1/2, etc.) as an
  automatic fallback for both Reading (Llama 3.3 70B / Llama 4 Scout vision)
  and Listening (Whisper-large-v3-turbo transcription + Llama reasoning).
"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel, Field

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"

GOOGLE_AUDIO_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-3.6-flash",
]

GOOGLE_MODELS = [
    *GOOGLE_AUDIO_MODELS,
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]

GROQ_TEXT_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]

GROQ_VISION_MODELS: list[str] = []

GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"

PLACEHOLDERS = {
    "",
    "PASTE_YOUR_GOOGLE_AI_STUDIO_KEY_HERE",
    "PASTE_YOUR_GROQ_KEY_HERE",
}


class QuestionDecision(BaseModel):
    question_id: str = Field(description="Exact question_id string from the prompt.")
    evidence: str = Field(
        description="Short exact quote or fact from the passage/audio/image that proves the answer."
    )
    chosen_letter: Literal["A", "B", "C", "D"] = Field(
        description="Single best answer letter (A, B, C, or D)."
    )


class GroupAnswers(BaseModel):
    answers: list[QuestionDecision]


def _clean_val(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        val = val[1:-1].strip()
    return val


def load_api_keys(env_path: Path = ENV_FILE) -> tuple[list[str], list[str]]:
    """Return (google_keys, groq_keys) preserving order and deduplicating.
    Reads .env directly so duplicate GOOGLE_API_KEY= lines are all collected."""
    load_dotenv(env_path)

    google_keys: list[str] = []
    groq_keys: list[str] = []

    def add_google(val: str) -> None:
        for part in val.split(","):
            c = _clean_val(part)
            if c and c not in PLACEHOLDERS and c not in google_keys:
                google_keys.append(c)

    def add_groq(val: str) -> None:
        for part in val.split(","):
            c = _clean_val(part)
            if c and c not in PLACEHOLDERS and c not in groq_keys:
                groq_keys.append(c)

    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            key_upper = k.strip().upper()
            val = _clean_val(v)
            if re.fullmatch(r"(GOOGLE|GEMINI)_API_KEY(_\d+|S)?", key_upper):
                add_google(val)
            elif re.fullmatch(r"GROQ_API_KEY(_\d+|S)?", key_upper):
                add_groq(val)

    # Also include any keys set via process environment
    for k, v in os.environ.items():
        ku = k.upper()
        if re.fullmatch(r"(GOOGLE|GEMINI)_API_KEY(_\d+|S)?", ku):
            add_google(v)
        elif re.fullmatch(r"GROQ_API_KEY(_\d+|S)?", ku):
            add_groq(v)

    return google_keys, groq_keys


def make_google_clients(google_keys: list[str], timeout_ms: int = 60000) -> list[genai.Client]:
    return [genai.Client(api_key=k, http_options=types.HttpOptions(timeout=timeout_ms)) for k in google_keys]


def make_groq_clients(groq_keys: list[str], timeout_s: float = 60.0) -> list[OpenAI]:
    return [OpenAI(base_url="https://api.groq.com/openai/v1", api_key=k, timeout=timeout_s) for k in groq_keys]


def _extract_json_object(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _groq_json_prompt_suffix() -> str:
    return (
        "\n\nRespond ONLY with a valid JSON object matching this exact schema:\n"
        '{"answers": [{"question_id": "<exact question_id>", "evidence": "<short proof>", "chosen_letter": "A|B|C|D"}]}'
    )


def solve_reading_with_groq(
    groq_clients: list[OpenAI],
    prompt_text: str,
    image_bytes_list: list[tuple[bytes, str]],
) -> tuple[list[QuestionDecision], str]:
    models = GROQ_VISION_MODELS if (image_bytes_list and GROQ_VISION_MODELS) else GROQ_TEXT_MODELS
    last_err = ""

    content: Any
    if image_bytes_list and GROQ_VISION_MODELS:
        parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text + _groq_json_prompt_suffix()}]
        for data, mime in image_bytes_list:
            b64 = base64.b64encode(data).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        content = parts
    else:
        note = "\n[Note: Image attachment omitted on text-only fallback; answer from text/transcript if possible.]" if image_bytes_list else ""
        content = prompt_text + note + _groq_json_prompt_suffix()

    for c_idx, client in enumerate(groq_clients, start=1):
        for model_name in models:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": content}],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                raw = resp.choices[0].message.content or ""
                parsed = GroupAnswers.model_validate_json(_extract_json_object(raw))
                return parsed.answers, f"groq:{model_name}#k{c_idx}"
            except Exception as exc:
                last_err = f"groq:{model_name}#k{c_idx}: {exc}"
                continue

    raise RuntimeError(f"All Groq models failed: {last_err}")


def solve_listening_with_groq(
    groq_clients: list[OpenAI],
    prompt_text: str,
    audio_items: list[tuple[str, bytes, str]],
    image_items: list[tuple[str, bytes, str]],
) -> tuple[list[QuestionDecision], str]:
    """Transcribe audio with Groq Whisper, then answer questions with Groq LLM (with vision if images exist)."""
    last_err = ""
    transcripts: list[str] = []

    for a_idx, (src, data, mime) in enumerate(audio_items, start=1):
        ext = ".mp3"
        if "aac" in mime or src.lower().endswith(".aac"):
            ext = ".aac"
        elif "wav" in mime or src.lower().endswith(".wav"):
            ext = ".wav"
        elif "m4a" in mime or src.lower().endswith(".m4a"):
            ext = ".m4a"
        elif "ogg" in mime or src.lower().endswith(".ogg"):
            ext = ".ogg"

        transcribed_text = ""
        for client in groq_clients:
            try:
                bio = io.BytesIO(data)
                bio.name = f"clip_{a_idx}{ext}"
                tr = client.audio.transcriptions.create(
                    file=bio,
                    model=GROQ_WHISPER_MODEL,
                    language="en",
                )
                transcribed_text = (getattr(tr, "text", None) or "").strip()
                if transcribed_text:
                    break
            except Exception as exc:
                last_err = f"groq-whisper: {exc}"
                continue
        if transcribed_text:
            transcripts.append(f"[Audio Clip {a_idx} Transcript]:\n{transcribed_text}")

    if not transcripts:
        raise RuntimeError(f"Groq Whisper failed to transcribe audio: {last_err}")

    combined_prompt = (
        prompt_text
        + "\n\n=== AUDIO TRANSCRIPT(S) ===\n"
        + "\n\n".join(transcripts)
        + "\n=== END TRANSCRIPTS ==="
    )
    img_pairs = [(d, m) for _, d, m in image_items]
    return solve_reading_with_groq(groq_clients, combined_prompt, img_pairs)


# Cooldown map: (key_index, model_name) -> monotonic timestamp when eligible again
_GOOGLE_COOLDOWN: dict[tuple[int, str], float] = {}


def run_google_with_rotation(
    google_clients: list[genai.Client],
    models: list[str],
    prompt_parts: list[Any],
    thinking_level: str,
    *,
    retries: int = 3,
    label: str = "group",
) -> tuple[list[QuestionDecision], str]:
    """Try every eligible (Google key, model) pair with cooldown tracking and jittered backoff."""
    last_err = "all Google keys/models are currently on cooldown"
    for attempt in range(retries):
        now = time.monotonic()
        tried_any = False

        for model_name in models:
            for k_idx, client in enumerate(google_clients, start=1):
                cd_until = _GOOGLE_COOLDOWN.get((k_idx, model_name), 0.0)
                if now < cd_until:
                    continue
                tried_any = True
                try:
                    cfg_kwargs: dict[str, Any] = {
                        "response_mime_type": "application/json",
                        "response_schema": GroupAnswers,
                        "temperature": 0.0,
                    }
                    if model_name.startswith("gemini-3") or model_name.startswith("gemini-4"):
                        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt_parts,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                    parsed = GroupAnswers.model_validate_json(resp.text)
                    tag = f"{model_name}#k{k_idx}" if len(google_clients) > 1 else model_name
                    return parsed.answers, tag
                except Exception as exc:
                    last_err = f"{model_name}#k{k_idx}: {exc}"
                    msg = str(exc).lower()
                    if any(k in msg for k in ("403", "permission_denied", "404", "not_found", "modality is not enabled")):
                        _GOOGLE_COOLDOWN[(k_idx, model_name)] = time.monotonic() + 3600.0
                        continue
                    if any(k in msg for k in ("429", "resource_exhausted", "quota")):
                        _GOOGLE_COOLDOWN[(k_idx, model_name)] = time.monotonic() + 300.0
                        continue
                    if any(k in msg for k in ("503", "unavailable", "504", "deadline")):
                        _GOOGLE_COOLDOWN[(k_idx, model_name)] = time.monotonic() + 45.0
                        continue
                    print(f"  [!] {model_name}#k{k_idx} error ({str(exc)[:90]}), trying next...", flush=True)
                    continue

        if not tried_any:
            # Clear short 503 cooldowns if nothing was eligible, then wait briefly before retrying
            now2 = time.monotonic()
            for k in list(_GOOGLE_COOLDOWN.keys()):
                if _GOOGLE_COOLDOWN[k] - now2 <= 60.0:
                    del _GOOGLE_COOLDOWN[k]
        if attempt + 1 < retries:
            wait_s = min(25, 4 * (2 ** attempt)) + random.uniform(0.5, 2.5)
            print(f"  [*] All Google keys/models busy; waiting {wait_s:.1f}s (retry {attempt + 2}/{retries})...", flush=True)
            time.sleep(wait_s)

    raise RuntimeError(f"All Google keys/models failed for {label}: {last_err}")
def preflight_google_models(
    google_clients: list[genai.Client],
    models: list[str],
    *,
    timeout_s: float = 12.0,
) -> list[str]:
    """Run a fast tiny-text preflight across all (key, model) pairs so large audio/image
    payloads are never uploaded to 403/404/429 endpoints. Returns models ordered with
    currently-responding OK models first."""
    if not google_clients or not models:
        return list(models)

    print(f"[*] Running quick Gemini preflight ({len(google_clients)} key(s) x {len(models)} model(s))...", flush=True)
    probe_clients = [
        genai.Client(api_key=c._api_client.api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        for c in google_clients
    ]

    def _probe(k_idx: int, client: genai.Client, m: str) -> tuple[int, str, str]:
        try:
            client.models.generate_content(model=m, contents="OK")
            return (k_idx, m, "OK")
        except Exception as exc:
            return (k_idx, m, str(exc).lower())

    ok_models: list[str] = []
    busy_models: list[str] = []
    results: dict[tuple[int, str], str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(probe_clients) * len(models))) as ex:
        futs = [
            ex.submit(_probe, k_idx, client, m)
            for k_idx, client in enumerate(probe_clients, start=1)
            for m in models
        ]
        for fut in concurrent.futures.as_completed(futs):
            k_idx, m, status = fut.result()
            results[(k_idx, m)] = status
            now = time.monotonic()
            if status == "OK":
                _GOOGLE_COOLDOWN.pop((k_idx, m), None)
            elif any(k in status for k in ("403", "permission_denied", "404", "not_found")):
                _GOOGLE_COOLDOWN[(k_idx, m)] = now + 3600.0
            elif any(k in status for k in ("429", "resource_exhausted", "quota")):
                _GOOGLE_COOLDOWN[(k_idx, m)] = now + 300.0

    for m in models:
        statuses = [results.get((k_idx, m), "") for k_idx in range(1, len(google_clients) + 1)]
        if any(s == "OK" for s in statuses):
            ok_models.append(m)
        elif any(any(k in s for k in ("503", "unavailable", "504", "deadline", "timed out")) for s in statuses):
            busy_models.append(m)

    ordered = ok_models + [m for m in busy_models if m not in ok_models]
    if not ordered:
        ordered = list(models)
    print(f"[*] Preflight ready — live models: {', '.join(ok_models) or 'none (retrying busy)'}", flush=True)
    return ordered