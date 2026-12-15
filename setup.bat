@echo off
echo ============================================================
echo PolypVision AI - Full Setup (Backend + Dataset + Frontend)
echo ============================================================
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE

python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.10+ is required in PATH.
    pause
    exit /b 1
)

node --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Node.js 18+ is required in PATH.
    pause
    exit /b 1
)

echo [1/3] Installing Python dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Python dependency installation failed.
    pause
    exit /b 1
)

echo.
echo [2/3] Preparing and validating Kvasir-SEG dataset...
python scripts\prepare_dataset.py
if errorlevel 1 (
    echo ERROR: Dataset preparation failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Installing frontend dependencies...
pushd frontend
call npm install
if errorlevel 1 (
    popd
    echo ERROR: npm install failed.
    pause
    exit /b 1
)
popd

echo.
echo Setup completed successfully.
echo Launch options:
echo   - Single command: .\scripts\start_local.ps1
echo   - Separate terminals: run_backend.bat and run_frontend.bat
pause
