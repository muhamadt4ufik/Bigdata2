@echo off
cd /d "%~dp0"
title Dashboard Prediksi Curah Hujan DTA Toba (LSTM)

echo ============================================================================
echo   Dashboard Prediksi Curah Hujan DTA Danau Toba (PyTorch LSTM + Flask)
echo ============================================================================
echo.

:: 1. Deteksi Python 3 yang valid (hindari alias Microsoft Store)
set "PY_CMD="
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3" & goto :found_python

python -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY_CMD=python" & goto :found_python

echo [ERROR] Python 3 tidak ditemukan di komputer ini.
echo Silakan unduh dan pasang Python 3.10+ dari:
echo   https://www.python.org/downloads/
echo PENTING: Centang opsi "Add python.exe to PATH" saat instalasi.
echo.
pause
exit /b 1

:found_python
for /f "delims=" %%v in ('%PY_CMD% --version') do echo [OK] Terdeteksi %%v

:: 2. Cek apakah .venv sudah ada dan masih valid
if not exist ".venv\Scripts\python.exe" goto :create_venv
".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
if not errorlevel 1 goto :venv_ready

echo [INFO] Folder .venv tidak kompatibel, membuat ulang .venv...
rmdir /s /q ".venv"

:create_venv
echo [INFO] Membuat virtual environment lokal .venv ...
%PY_CMD% -m venv .venv --system-site-packages >nul 2>&1
if not exist ".venv\Scripts\python.exe" %PY_CMD% -m venv .venv
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Gagal membuat .venv. Pastikan modul venv Python tersedia.
    pause
    exit /b 1
)

:venv_ready
set "VENV_PY=.venv\Scripts\python.exe"

:: 3. Cek seluruh library yang dibutuhkan
"%VENV_PY%" -c "import flask, torch, pandas, openpyxl, sklearn, scipy, numpy" >nul 2>&1
if not errorlevel 1 goto :libs_ready

echo [INFO] Library belum lengkap. Menginstall dari requirements.txt...
echo [INFO] Proses pertama kali membutuhkan koneksi internet.
echo.
"%VENV_PY%" -m pip install --upgrade pip
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Gagal menginstall library dari requirements.txt.
    echo Periksa koneksi internet Anda lalu coba jalankan ulang file ini.
    pause
    exit /b 1
)
echo [OK] Seluruh library berhasil dipasang.
goto :check_artifacts

:libs_ready
echo [OK] Seluruh library Python sudah siap.

:check_artifacts
if exist "artifacts\models_bundle.pt" goto :run_server
echo [INFO] Artefak model belum ditemukan, melatih model LSTM terlebih dahulu...
"%VENV_PY%" train.py
if errorlevel 1 (
    echo [ERROR] Gagal melatih model.
    pause
    exit /b 1
)

:run_server
echo.
echo [INFO] Menyalakan server dashboard di http://127.0.0.1:5000 ...
echo [INFO] Jendela ini JANGAN ditutup selama dashboard digunakan.
echo [INFO] Tekan Ctrl+C untuk menghentikan server.
echo.

start "" cmd /c "timeout /t 5 /nobreak >nul && start http://127.0.0.1:5000"
"%VENV_PY%" app.py

echo.
echo [INFO] Server berhenti.
pause
