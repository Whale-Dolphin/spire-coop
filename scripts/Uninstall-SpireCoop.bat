@echo off
setlocal DisableDelayedExpansion
title Uninstall SpireCoop Local AI
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall_win.ps1"
if errorlevel 1 (
    echo Close the game and AI first. If needed, repair with Install-SpireCoop.bat and retry.
    pause
    exit /b 1
)
if /i "%~dp0"=="%LOCALAPPDATA%\SpireCoop\" if not exist "%~dp0installed.json" if not exist "%~dp0uninstall_win.ps1" (
    rem End the batch context first so cmd does not re-open a deleted script.
    (goto) 2>nul & del /q "%~f0"
)
exit /b 0
