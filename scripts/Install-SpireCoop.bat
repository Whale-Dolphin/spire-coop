@echo off
setlocal EnableDelayedExpansion
set "PYTHONHOME="
set "PYTHONPATH="
chcp 65001 >nul 2>&1
title SpireCoop AI One-Click Installer

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
set "LOCAL_PS1=%SCRIPT_DIR%\install_win.ps1"

echo ============================================================
echo   SpireCoop AI Installer (GPU Accelerated, No Python Needed)
echo ============================================================
echo.

if exist "%LOCAL_PS1%" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%LOCAL_PS1%" -BundleDir "%SCRIPT_DIR%" %*
) else (
    echo [SpireCoop] Downloading latest Windows installer script...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$s = Invoke-RestMethod -Uri 'https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1' -UseBasicParsing; & ([scriptblock]::Create($s)) -BundleDir '%SCRIPT_DIR%'"
)

set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [SpireCoop] Installation exited with code %RC%.
    echo Press any key to close...
    pause >nul
)
exit /b %RC%
