@echo off
setlocal DisableDelayedExpansion
title Uninstall SpireCoop Local AI
(
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall_win.ps1" %*
  if errorlevel 1 (
    echo Close the game and AI first. If needed, repair with Install-SpireCoop.bat and retry.
    pause
    exit /b 1
  )
  exit /b 0
)
