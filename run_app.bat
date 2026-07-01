@echo off
title Fire Detection System
cd /d "%~dp0"

echo.
echo ================================================
echo    Fire Detection System
echo ================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found
    pause
    exit /b 1
)

echo [*] Starting server...
echo.
echo   If browser does not open automatically,
echo   look for the URL below and open it manually.
echo.

.venv\Scripts\python.exe app.py
pause
