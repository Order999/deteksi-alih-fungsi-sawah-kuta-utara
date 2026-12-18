@echo off
title Validasi Titik Transisi Independen - Kuta Utara (2018 vs 2026)
cd /d "%~dp0"

echo ==============================================================================
echo   VALIDASI TRANSISI INDEPENDEN (OLOFSSON 2014) - KECAMATAN KUTA UTARA
echo ==============================================================================
echo.

if exist "venv\Scripts\streamlit.exe" (
    venv\Scripts\streamlit.exe run app_validasi_transisi.py
    goto :end
)

python -m streamlit run app_validasi_transisi.py

:end
if %errorlevel% neq 0 (
    echo.
    echo [INFO] Aplikasi ditutup atau terjadi gangguan.
    pause
)
