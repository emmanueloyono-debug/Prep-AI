@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u solve_exam.py %*
if errorlevel 1 pause