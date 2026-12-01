@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u solve_page.py %*
if errorlevel 1 pause