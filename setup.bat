@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv
)
echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo.
    echo [!] Created .env from .env.example.
    echo     Open .env and paste your free Google AI Studio API key before running.
)
echo.
echo Setup complete!
pause