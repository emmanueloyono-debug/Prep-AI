@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" agent.py %*
if errorlevel 1 pause