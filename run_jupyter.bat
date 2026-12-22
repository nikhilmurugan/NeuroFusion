@echo off
title NeuroFusion Jupyter Notebook Server
color 0A
cd /d "%~dp0"

echo ======================================================================
echo  NeuroFusion: Jupyter Exploratory Environment
echo ======================================================================
echo [1/2] Verifying Jupyter Notebook installation...
where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python is not found in your system PATH.
    pause
    exit /b 1
)

python -m notebook --version >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Jupyter Notebook module is not installed for this Python.
    echo Please run: pip install notebook==6.5.7
    pause
    exit /b 1
)

echo [2/2] Launching Jupyter Notebook for notebooks directory...
echo ======================================================================
echo Opening notebooks directory: %~dp0notebooks
echo Press CTRL+C in this terminal to shut down the notebook server.
echo ======================================================================
echo.

python -m notebook --notebook-dir=notebooks
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Jupyter Notebook server exited with error code %ERRORLEVEL%.
    pause
)
