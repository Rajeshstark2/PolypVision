@echo off
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
echo Starting PolypVision AI FastAPI backend on http://127.0.0.1:8000 ...
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
