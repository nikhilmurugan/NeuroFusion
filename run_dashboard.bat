@echo off
title NeuroFusion Analytics Dashboard
color 0B
cd /d "%~dp0"

echo ======================================================================
echo  NeuroFusion: Multimodal Deep Learning Platform
echo ======================================================================
echo [1/3] Verifying Python interpreter...
where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python is not found in your system PATH.
    echo Please install Python 3.8+ and ensure it is added to PATH.
    pause
    exit /b 1
)

python --version

echo.
echo [2/3] Checking core dependencies (PyTorch, Flask, NumPy)...
python -c "import torch, flask, numpy, PIL; print('  [OK] All core dependencies verified. PyTorch version:', torch.__version__)"
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Missing required Python packages.
    echo Please run: pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo [3/3] Launching NeuroFusion Application Server...
echo ======================================================================
echo  * Local Dashboard URL: http://127.0.0.1:5000
echo  * EEG Explorer:       http://127.0.0.1:5000/eeg
echo  * Brain MRI Gallery:  http://127.0.0.1:5000/mri
echo  * Model Laboratory:   http://127.0.0.1:5000/models
echo  * Benchmarking Suite: http://127.0.0.1:5000/benchmarking
echo ======================================================================
echo Press CTRL+C to terminate the server.
echo.

python app.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Flask server exited unexpectedly with error code %ERRORLEVEL%.
    pause
)
