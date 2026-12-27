@echo off
chcp 65001 >nul
echo ======================================================================
echo   CAI DAT MOI TRUONG CHO LAPTOP MSI GAMING GF63 (WINDOWS 10/11)
echo ======================================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang khoi tao moi truong ao .venv...
    python -m venv .venv
)

echo [2/3] Dang cai dat cac thu vien Computer Vision...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

echo [3/3] Dang tai va kiem dinh mo hinh ONNX (YuNet + SFace + Haar)...
.venv\Scripts\python.exe models\download_models.py

echo.
echo [HOAN TAT] He thong da san sang! Hay chay file 2_Thu_Thap_Du_Lieu_Lop.bat hoac 3_Chay_Kiosk_Diem_Danh.bat
pause
