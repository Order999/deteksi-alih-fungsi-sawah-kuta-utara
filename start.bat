@echo off
title PCD Kuta Utara - Dashboard Alih Fungsi Lahan Sawah (2018 - 2026)
cd /d "%~dp0"

echo ==============================================================================
echo      KECAMATAN KUTA UTARA: MONITORING ALIH FUNGSI SAWAH (2018 - 2026)
echo ==============================================================================
echo.

if exist "venv\Scripts\streamlit.exe" (
    echo Menjalankan Streamlit menggunakan venv lokal...
    echo Dashboard akan terbuka di browser (http://localhost:8501^)...
    venv\Scripts\streamlit.exe run app.py
    goto :end
)

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] venv lokal maupun Python di PATH tidak ditemukan!
    pause
    exit /b 1
)

echo [1/2] Memeriksa dependensi dari requirements.txt...
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Gagal menginstal dependensi.
    pause
    exit /b 1
)

echo [2/2] Memulai server Streamlit Web Dashboard...
python -m streamlit run app.py

:end
if %errorlevel% neq 0 (
    echo.
    echo [INFO] Aplikasi telah ditutup atau terjadi gangguan.
    pause
)
