"""AI Browser Agent powered by browser-use 1.0 + Google Gemini free API.

Supports two free, local browser modes:
  1. fresh  - Opens a clean visible Chrome window controlled by the AI.
  2. attach - Connects directly to your already-open Google Chrome browser
              and lets you pick the exact tab to work on.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any

from dotenv import load_dotenv

import llm_router

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
PLACEHOLDER_KEY = "PASTE_YOUR_GOOGLE_AI_STUDIO_KEY_HERE"
DEFAULT_MODEL = "gemini-4-hydrogen"
FALLBACK_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
INTERNAL_PREFIXES = ("chrome://", "chrome-extension://", "devtools://", "about:", "edge://")

ACCURACY_SYSTEM_MESSAGE = """Accuracy & reliability rules for quizzes, forms, and reading-comprehension pages:
1. NEVER dump all questions and long reading passages in a single giant js() print (large output gets truncated and causes blind guessing).
2. Work systematically in small batches: read ONE passage / document set and its linked questions (2-5 questions at a time) in full before deciding any answer.
3. Check whether reading passages, emails, charts, or tables contain <img>, <canvas>, <svg>, or <iframe> elements. If so, scroll them into view and call screenshot() to read them visually.
4. Spend at most 1-2 steps discovering how clicking an option registers on the page; do not waste dozens of steps testing DOM clicks.
5. For every question, base your choice strictly on the passage/question text you actually observed, and match options by exact option text/value (never blindly guess DOM indices).
6. After selecting answers for a batch, verify in the DOM that each intended answer is actually marked selected/checked.
7. Before clicking Submit/Validate (if requested), confirm that 0 required questions are left unanswered.
8. STAY ON THIS EXACT PAGE: NEVER call new_tab(), goto_url(), or close_tab(), and NEVER click external links, logos, menus, or navigation buttons that leave the assigned page URL."""


def load_config(model_override: str | None = None) -> tuple[list[str], list[str], list[str]]:
    google_keys, groq_keys = llm_router.load_api_keys(ENV_FILE)
    if not google_keys and not groq_keys:
        print("\n[!] No Google or Groq API key is configured yet.")
        print("    1. Go to: https://aistudio.google.com/apikey (free Google key) or https://console.groq.com/keys")
        print(f"    2. Open {ENV_FILE}")
        print("    3. Paste your key(s) and save.")
        print("    4. Run this script again.\n")
        sys.exit(1)

    primary = (model_override or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    if model_override:
        return google_keys, groq_keys, [primary]
    models = [primary] + [m for m in FALLBACK_MODELS if m != primary]
    return google_keys, groq_keys, models


def normalize_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned.startswith(("http://", "https://", "file://")):
        cleaned = f"https://{cleaned}"
    return cleaned


def list_open_tabs(browser: Any) -> list[dict[str, str]]:
    """Return user-visible page tabs from the attached Chrome instance."""
    try:
        targets = browser._cdp()("Target.getTargets").get("targetInfos", [])
    except Exception:
        return []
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


def activate_tab(browser: Any, target_id: str) -> None:
    if not target_id:
        return
    try:
        browser._cdp()("Target.activateTarget", targetId=target_id)
    except Exception:
        pass


def select_attached_tab(
    browser: Any, tab_query: str | None, url: str | None, interactive: bool
) -> dict[str, str] | None:
    """Pick a specific Chrome tab by --tab filter, --url match, or interactive numbered menu."""
    tabs = list_open_tabs(browser)
    if not tabs:
        return None

    if tab_query:
        q = tab_query.strip().lower()
        matches = [t for t in tabs if q in t["title"].lower() or q in t["url"].lower()]
        if matches:
            chosen = matches[0]
            activate_tab(browser, chosen["targetId"])
            print(f"[*] Selected matching tab: {chosen['title']} ({chosen['url']})")
            return chosen
        print(f"[!] No open Chrome tab matched '{tab_query}'. Letting the AI search tabs instead.")
        return None

    if url:
        norm = normalize_url(url).lower()
        matches = [t for t in tabs if norm in t["url"].lower()]
        if matches:
            chosen = matches[0]
            activate_tab(browser, chosen["targetId"])
            print(f"[*] Found already-open tab: {chosen['title']} ({chosen['url']})")
            return chosen
        return None

    if len(tabs) == 1:
        chosen = tabs[0]
        activate_tab(browser, chosen["targetId"])
        print(f"[*] Using the only open Chrome tab: {chosen['title']} ({chosen['url']})")
        return chosen

    if not interactive:
        return None

    print("\nOpen tabs in your Google Chrome:")
    for i, t in enumerate(tabs, start=1):
        title = t["title"][:65] + ("..." if len(t["title"]) > 65 else "")
        short_url = t["url"][:75] + ("..." if len(t["url"]) > 75 else "")
        print(f"  [{i}] {title}")
        print(f"      {short_url}")

    while True:
        choice = input(f"\nWhich tab should the AI work on? [1-{len(tabs)}, or Enter for auto]: ").strip()
        if not choice:
            return None
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(tabs):
                chosen = tabs[idx - 1]
                activate_tab(browser, chosen["targetId"])
                print(f"[*] Focusing tab [{idx}]: {chosen['title']}\n")
                return chosen
        q = choice.lower()
        matches = [t for t in tabs if q in t["title"].lower() or q in t["url"].lower()]
        if matches:
            chosen = matches[0]
            activate_tab(browser, chosen["targetId"])
            print(f"[*] Focusing matching tab: {chosen['title']}\n")
            return chosen
        print(f"Please enter a number between 1 and {len(tabs)}, part of a tab name, or press Enter.")


def build_task(
    url: str | None,
    task: str,
    mode: str,
    selected_tab: dict[str, str] | None = None,
    tab_query: str | None = None,
) -> str:
    instruction = task.strip()
    if selected_tab:
        return (
            f"Switch to the already-open Chrome tab titled {selected_tab['title']!r} "
            f"(URL: {selected_tab['url']}) using switch_tab(), do NOT open a different website unless instructed, "
            f"and complete this task on that page: {instruction}"
        )
    if url:
        cleaned = normalize_url(url)
        if mode == "attach":
            return (
                f"Switch to the open tab at {cleaned} (or open {cleaned} in a new tab if it is not open) "
                f"and then: {instruction}"
            )
        return f"Open {cleaned} and then: {instruction}"
    if mode == "attach" and tab_query:
        return (
            f"Find and switch to the open Chrome tab matching {tab_query!r} using list_tabs() and switch_tab(), "
            f"and then: {instruction}"
        )
    if mode == "attach":
        return (
            "Inspect the currently open tabs in Chrome with list_tabs(), switch to the relevant active page "
            f"with switch_tab(), and complete this task: {instruction}"
        )
    return instruction


def prompt_interactive(args: argparse.Namespace) -> argparse.Namespace:
    print("\n=== AI Browser Agent (Google Gemini Free API) ===")
    if not args.mode_explicit:
        print("Choose browser mode:")
        print("  [1] Fresh Chrome window (opens a clean Chrome window)")
        print("  [2] Attach to your already-open Chrome browser (pick a tab you already opened)")
        choice = input("Mode [1/2, default 2]: ").strip()
        args.mode = "fresh" if choice == "1" else "attach"

    if not args.url and args.mode == "fresh":
        args.url = input("Website URL (e.g. https://example.com): ").strip() or None

    return args


def prompt_task_if_missing(args: argparse.Namespace) -> None:
    if not args.task:
        print("Examples:")
        print("  - Answer questions 1 to 10 carefully by reading each full passage; do NOT submit yet")
        print("  - Answer all questions on this page carefully, verify none are unanswered, and click Submit")
        args.task = input("\nWhat should the AI do on this page? ").strip()
        while not args.task:
            args.task = input("Please enter an instruction for the AI: ").strip()


def is_retryable_model_error(text: str) -> bool:
    lower = text.lower()
    return any(
        token in lower
        for token in (
            "503",
            "unavailable",
            "high demand",
            "429",
            "resource_exhausted",
            "quota",
            "404",
            "not_found",
            "no longer available",
        )
    )


async def run_agent(
    args: argparse.Namespace,
    google_keys: list[str],
    groq_keys: list[str],
    model_candidates: list[str],
    interactive_session: bool,
) -> None:
    from browser_use import Agent, Browser, ChatGoogle, ChatOpenAI

    if args.mode == "attach":
        print("\n[*] Connecting to your open Google Chrome browser...")
        print("    (If Chrome asks 'Allow remote debugging?', click Allow.)")
        allowed = None
        if args.url and not args.allow_navigation:
            parsed = urlsplit(normalize_url(args.url))
            if parsed.scheme in ("http", "https") and parsed.netloc:
                allowed = [f"{parsed.scheme}://{parsed.netloc}"]
        browser = Browser("chrome", keep_alive=True, allowed_domains=allowed)
        await browser.start()
        can_prompt = sys.stdin.isatty() and not args.all_tabs
        selected_tab = select_attached_tab(browser, args.tab, args.url, interactive=can_prompt)
    elif args.profile:
        print(f"\n[*] Launching Chrome with a temporary copy of profile '{args.profile}'...\n")
        browser = Browser(
            "chrome",
            profile=args.profile,
            headless=args.headless,
            keep_alive=True,
        )
        selected_tab = None
    else:
        print("\n[*] Launching a fresh local Chrome window...\n")
        allowed = None
        if args.url and not args.allow_navigation:
            parsed = urlsplit(normalize_url(args.url))
            if parsed.scheme in ("http", "https") and parsed.netloc:
                allowed = [f"{parsed.scheme}://{parsed.netloc}"]
        browser = Browser(
            "chromium",
            headless=args.headless,
            keep_alive=True,
            allowed_domains=allowed,
        )
        selected_tab = None

    prompt_task_if_missing(args)
    full_task = build_task(args.url, args.task, args.mode, selected_tab=selected_tab, tab_query=args.tab)
    print(f"[*] Task      : {full_task}")
    print(f"[*] Reasoning : {args.reasoning} | Max steps: {args.max_steps}")

    browser_opened = args.mode == "attach"
    last_errors: list[str] = []
    final_result_obj = None
    active_agent = None

    llm_attempts: list[tuple[str, Any]] = [
        (f"{m}#k{k_idx}", ChatGoogle(model=m, api_key=gkey))
        for m in model_candidates
        for k_idx, gkey in enumerate(google_keys, start=1)
    ] + [
        (f"groq:{gm}#k{k_idx}", ChatOpenAI(model=gm, base_url="https://api.groq.com/openai/v1", api_key=qkey))
        for gm in llm_router.GROQ_TEXT_MODELS
        for k_idx, qkey in enumerate(groq_keys, start=1)
    ]

    try:
        for idx, (label, llm) in enumerate(llm_attempts):
            print(f"\n[*] Using model: {label}")
            agent = Agent(
                task=full_task,
                llm=llm,
                browser=browser,
                reasoning=args.reasoning,
                extend_system_message=ACCURACY_SYSTEM_MESSAGE,
                judge=False,  # Saves free-tier Gemini API requests
                highlight_actions=True,
            )

            result = await agent.run(max_steps=args.max_steps, timeout=args.timeout)
            browser_opened = browser_opened or bool(result.steps) or browser._env is not None
            errors = [str(e) for e in (result.errors() or [])]
            error_blob = " ".join(errors)

            if (
                result.status == "error"
                and result.steps == 0
                and idx + 1 < len(llm_attempts)
                and is_retryable_model_error(error_blob)
            ):
                print(f"[!] '{label}' unavailable/rate-limited; switching to '{llm_attempts[idx + 1][0]}'...")
                last_errors = errors
                continue

            final_result_obj = result
            active_agent = agent
            last_errors = errors
            break

        def print_result(res: Any, errs: list[str]) -> None:
            print("\n================ RESULT ================")
            if res and res.final_result():
                print(res.final_result())
            elif res:
                print(f"Status: {res.status} (steps: {res.steps})")
                if errs:
                    print("Errors:")
                    for err in errs:
                        print(f"  - {err}")
            else:
                print("All candidate models failed:")
                for err in errs:
                    print(f"  - {err}")
            print("========================================\n")

        print_result(final_result_obj, last_errors)

        if not final_result_obj or final_result_obj.status == "error":
            sys.exit(1)

        # In interactive sessions, allow follow-up instructions on the same browser session
        while interactive_session and sys.stdin.isatty() and active_agent is not None:
            try:
                follow_up = input("Next instruction (or press Enter to finish): ").strip()
            except EOFError:
                break
            if not follow_up:
                break
            active_agent.add_new_task(follow_up)
            next_result = await active_agent.run(max_steps=args.max_steps, timeout=args.timeout)
            print_result(next_result, [str(e) for e in (next_result.errors() or [])])
    finally:
        if args.mode != "attach":
            if args.keep_open and browser_opened:
                try:
                    input("Browser kept open for review. Press Enter to close it...")
                except EOFError:
                    pass
            await browser.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a free local AI browser agent powered by Google Gemini API."
    )
    parser.add_argument(
        "--mode",
        choices=["fresh", "attach"],
        default=None,
        help="'fresh' launches a clean Chrome window; 'attach' connects to your open Chrome.",
    )
    parser.add_argument("--url", help="Optional URL to open or match in Chrome.")
    parser.add_argument(
        "--tab",
        help="Part of the title or URL of an already-open Chrome tab (for '--mode attach').",
    )
    parser.add_argument(
        "--all-tabs",
        action="store_true",
        help="Skip the interactive tab picker in '--mode attach' and let the AI inspect all tabs.",
    )
    parser.add_argument("--task", help="Instructions for the AI agent.")
    parser.add_argument(
        "--model",
        help=f"Specific Gemini model ID to force (disables fallback; default from .env: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--reasoning",
        choices=["low", "medium", "high"],
        default="high",
        help="Model thinking effort (default: high for better accuracy).",
    )
    parser.add_argument(
        "--profile",
        help="Optional Chrome profile name (e.g. 'Default' or 'Profile 1') to copy for a run.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=80,
        help="Maximum agent steps before stopping (default: 80).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="Maximum run duration in seconds (default: 900).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Chrome without a visible window (only for 'fresh' mode).",
    )
    parser.add_argument(
        "--allow-navigation",
        action="store_true",
        help="Allow the agent to navigate to other domains (by default it is locked to the target page/domain).",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the fresh Chrome window open after finishing until you press Enter.",
    )
    args = parser.parse_args()
    args.mode_explicit = args.mode is not None
    if args.mode is None:
        args.mode = "attach" if args.tab else "fresh"
    return args


def main() -> None:
    args = parse_args()
    google_keys, groq_keys, model_candidates = load_config(args.model)
    interactive_session = not bool(args.task)
    if interactive_session:
        args = prompt_interactive(args)
        if args.mode == "fresh" and not args.headless:
            args.keep_open = True
    try:
        asyncio.run(run_agent(args, google_keys, groq_keys, model_candidates, interactive_session))
    except KeyboardInterrupt:
        print("\n[*] Cancelled by user.")
    except SystemExit:
        raise
    except Exception as exc:
        print(f"\n[!] Unexpected error: {exc}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()