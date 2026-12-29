@echo off
title Validasi Sampel Training RF - Kecamatan Kuta Utara (2018 & 2026)
cd /d "%~dp0"

echo ==============================================================================
echo   VALIDASI & PENAMBAHAN SAMPEL TRAINING RF - KECAMATAN KUTA UTARA
echo ==============================================================================
echo.

if exist "venv\Scripts\streamlit.exe" (
    echo Menjalankan Streamlit menggunakan venv lokal...
    venv\Scripts\streamlit.exe run app_validasi_sampel.py
    goto :end
)

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] venv lokal maupun Python di PATH tidak ditemukan!
    pause
    exit /b 1
)

python -m streamlit run app_validasi_sampel.py

:end
if %errorlevel% neq 0 (
    echo.
    echo [INFO] Aplikasi telah ditutup atau terjadi gangguan.
    pause
)
