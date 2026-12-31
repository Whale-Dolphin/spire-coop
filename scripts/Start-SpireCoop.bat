@echo off
setlocal DisableDelayedExpansion
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
chcp 65001 >nul 2>&1
title SpireCoop AI Launcher

set "SCRIPT_DIR=%~dp0"
set "APPDATA_ROOT=%LOCALAPPDATA%\SpireCoop"

set "PY="
if not defined PY if exist "%SCRIPT_DIR%runtime\python.exe" set "PY=%SCRIPT_DIR%runtime\python.exe"
if not defined PY if exist "%SCRIPT_DIR%runtime\Scripts\python.exe" set "PY=%SCRIPT_DIR%runtime\Scripts\python.exe"
if not defined PY if exist "%APPDATA_ROOT%\runtime\python.exe" set "PY=%APPDATA_ROOT%\runtime\python.exe"
if not defined PY if exist "%APPDATA_ROOT%\runtime\Scripts\python.exe" set "PY=%APPDATA_ROOT%\runtime\Scripts\python.exe"

if not defined PY if exist "%APPDATA_ROOT%\venv\Scripts\python.exe" set "PY=%APPDATA_ROOT%\venv\Scripts\python.exe"

if not defined PY (
    where python >nul 2>&1
    if not errorlevel 1 set "PY=python"
)

if not defined PY (
    echo [SpireCoop] Portable runtime not found. Running one-line Windows installer...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1 | iex"
    if errorlevel 1 (
        echo.
        echo [SpireCoop] Setup failed. Press any key to close...
        pause >nul
        exit /b 1
    )
    exit /b 0
)

set "LAUNCHER="
if exist "%APPDATA_ROOT%\app\spirecoop_launcher.py" set "LAUNCHER=%APPDATA_ROOT%\app\spirecoop_launcher.py"
if not defined LAUNCHER if exist "%SCRIPT_DIR%app\spirecoop_launcher.py" set "LAUNCHER=%SCRIPT_DIR%app\spirecoop_launcher.py"
if not defined LAUNCHER if exist "%SCRIPT_DIR%spirecoop_launcher.py" set "LAUNCHER=%SCRIPT_DIR%spirecoop_launcher.py"

if not defined LAUNCHER (
    echo [SpireCoop] ERROR: spirecoop_launcher.py not found next to this script or in %APPDATA_ROOT%\app
    pause
    exit /b 1
)

echo [SpireCoop] Starting local multiplayer AI server (127.0.0.1:19042)...
set "MODE="
if /i "%LAUNCHER%"=="%APPDATA_ROOT%\app\spirecoop_launcher.py" set "MODE=--background"
"%PY%" -u "%LAUNCHER%" %MODE% %*
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [SpireCoop] Launcher exited with code %RC%. Press any key to close...
    pause >nul
)
exit /b %RC%
