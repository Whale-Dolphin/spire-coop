@echo off
setlocal DisableDelayedExpansion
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
    echo Extract the entire ZIP, then double-click Install-SpireCoop.bat.
    pause
    exit /b 1
)

set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [SpireCoop] Installation exited with code %RC%.
    echo Press any key to close...
    pause >nul
)
exit /b %RC%
