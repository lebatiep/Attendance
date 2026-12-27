@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ======================================================================
echo   CHAY BO THUC NGHIEM & VE DO THI ROC / PR / ABLATION / FLANN (300 DPI)
echo   (Tu dong dung du lieu that cua lop trong data\enrolled_faces neu co!)
echo ======================================================================
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe benchmarks\run_all_benchmarks.py
) else (
    python benchmarks\run_all_benchmarks.py
)
pause
