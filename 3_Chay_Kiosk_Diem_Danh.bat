@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe attendance_app.py %*
) else (
    python attendance_app.py %*
)
pause
