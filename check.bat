@echo off
cd /d "%~dp0"
echo ================================================
echo   Diagnostic Script
echo ================================================
echo Current Dir: %CD%
echo.

echo [1] Check Python...
.venv\Scripts\python.exe --version
if errorlevel 1 (
    echo [FAIL] Python not found
    pause
    exit /b 1
)

echo [2] Check key imports...
.venv\Scripts\python.exe -c "import gradio; import ultralytics; import cv2; import torch; print('All imports OK')"
if errorlevel 1 (
    echo [FAIL] Missing dependencies
    pause
    exit /b 1
)

echo [3] Check if app can load model...
.venv\Scripts\python.exe -c "from app import model; print('Model OK:', model is not None)"
if errorlevel 1 (
    echo [FAIL] App import failed
    pause
    exit /b 1
)

echo [4] Try starting app (will run for 8 seconds)...
start "FireDetection" .venv\Scripts\python.exe app.py
timeout /t 8 /nobreak >nul

echo [5] Test HTTP connection...
.venv\Scripts\python.exe -c "import urllib.request; r=urllib.request.urlopen('http://127.0.0.1:7860', timeout=5); print('HTTP Status:', r.status)"
if errorlevel 1 (
    echo [FAIL] Cannot connect to http://127.0.0.1:7860
    echo Trying localhost...
    .venv\Scripts\python.exe -c "import urllib.request; r=urllib.request.urlopen('http://localhost:7860', timeout=5); print('HTTP Status:', r.status)" 2>nul
    if errorlevel 1 (
        echo [FAIL] Cannot connect to localhost either
        echo.
        echo POSSIBLE CAUSES:
        echo - Windows Firewall blocking Python
        echo - Another program using port 7860
        echo - Run: netstat -ano ^| findstr 7860
        echo   to see what is using the port
    )
) else (
    echo [PASS] Server is working! Open http://127.0.0.1:7860
    start http://127.0.0.1:7860
)

echo.
echo ================================================
echo   Diagnostic Complete
echo ================================================
pause
