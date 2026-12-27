@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe enroll_app.py %*
) else (
    python enroll_app.py %*
)
pause
