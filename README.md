# Prep-AI

Free ($0) local AI browser automation & page-locked quiz/exercise solver powered by **Google Gemini's free API tier** and **Chrome DevTools Protocol** (`browser-use` 1.0 + `google-genai`).

## Features

- **Page-Locked Multimodal Solver (`solve_page.py` / `solve.bat`):**
  - Attaches directly to your already-open Google Chrome tab and **cannot leave the page**.
  - Extracts reading passages and questions in clean groups (avoiding text truncation).
  - Downloads and attaches passage images (tables, notices, schedules, charts) directly to Gemini.
  - Solves one passage group at a time using structured JSON output + `HIGH` thinking level, clicks each answer in the DOM, and verifies `0` unanswered questions before optional submission.
- **Page-Locked Listening Solver (`solve_listening.py` / `listen.bat`):**
  - Attaches to your open Chrome tab, detects audio tracks (`<audio>`, custom player attributes, loaded audio resources, or a manual `--audio` file/URL), and fetches them using your logged-in Chrome session.
  - Sends audio + any attached images (e.g. TOEIC Part 1 photos or Part 3/4 charts) + questions natively to Gemini, supports spoken-only options (Parts 1 & 2) and 3-option questions, clicks answers in the DOM, and verifies `0` unanswered before optional `--submit`.
- **General Browser Agent (`agent.py` / `run.bat`):**
  - Supports both a **fresh Chrome window** and **attaching to an open Chrome tab** (with an interactive numbered tab picker).
  - Enforces domain locking (`allowed_domains`) by default unless `--allow-navigation` is passed.
  - Automatically falls back across free-tier Gemini models (`gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3-flash-preview`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`) if a model returns `503` or `429`.

## Quick Setup (Windows)

1. Clone this repository:
   ```powershell
   git clone https://github.com/emmanueloyono-debug/Prep-AI.git
   cd Prep-AI
   ```
2. Run `setup.bat` (creates `.venv`, installs dependencies from `requirements.txt`, and creates `.env` from `.env.example`).
3. Get a free API key (no credit card required) at https://aistudio.google.com/apikey.
4. Open `.env` and replace `PASTE_YOUR_GOOGLE_AI_STUDIO_KEY_HERE` with your key.

## Usage

### 1. Enable Chrome Remote Debugging (one-time for open-tab mode)
In Google Chrome, open `chrome://inspect/#remote-debugging` and check **Allow remote debugging for this browser instance**. Click **Allow** when Chrome prompts on first connection.

### 2. Page-Locked Solver (`solve.bat`)
- **Answer only (review before submitting):**
  ```powershell
  .\solve.bat --match "prepmyfuture.com/platform/exercises/continue"
  ```
- **Answer and click Validate/Submit automatically:**
  ```powershell
  .\solve.bat --match "id=22435707" --submit
  ```

### 3. Listening Comprehension Solver (`listen.bat`)
- **Interactive tab picker (review before submitting):**
  ```powershell
  .\listen.bat
  ```
- **Match a specific Chrome tab:**
  ```powershell
  .\listen.bat --match "prepmyfuture.com/platform/exercises/continue"
  ```
- **Answer and click Validate/Submit automatically:**
  ```powershell
  .\listen.bat --match "id=22435707" --submit
  ```
- **Optional manual audio file/URL override:**
  ```powershell
  .\listen.bat --match "prepmyfuture.com" --audio "C:\path\to\track.mp3"
  ```

### 4. General Browser Agent (`run.bat`)
- **Interactive mode (tab picker + follow-up instructions):**
  ```powershell
  .\run.bat
  ```
- **Direct CLI example:**
  ```powershell
  .\run.bat --mode attach --tab "forms.google" --task "Answer all questions on this page without submitting"
  ```

## Notes & Privacy

- **Free-tier privacy:** Google's free Gemini API tier may use inputs/outputs to improve Google products — do not run it on pages with passwords, banking, or sensitive personal data.
- **Demo page:** `demo_quiz.html` is included for safe local testing.
### 4. Full Multi-Phase Exam Orchestrator (`exam.bat`)
Automatically iterates through every unfinished part (Listening + Reading) on an exam overview page, validates each part, and continues to the next phase:
```powershell
.\exam.bat --match "id=2610806"
```