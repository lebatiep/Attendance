@echo off
chcp 65001 >nul
cd /d "%~dp0"
start "" "http://localhost:8000"
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe web_app.py
) else (
    python web_app.py
)
pause
