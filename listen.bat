@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u solve_listening.py %*
if errorlevel 1 pause
