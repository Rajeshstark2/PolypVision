@echo off
cd /d "%~dp0frontend"
echo Starting PolypVision AI React frontend on http://localhost:5173 ...
call npm run dev
pause
