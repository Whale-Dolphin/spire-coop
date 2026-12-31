@echo off
setlocal DisableDelayedExpansion
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "ROOT=%LOCALAPPDATA%\SpireCoop"
if not exist "%ROOT%\runtime\python.exe" goto missing
if not exist "%ROOT%\app\bundle_setup.py" goto missing
"%ROOT%\runtime\python.exe" -B "%ROOT%\app\bundle_setup.py" --diagnose
if errorlevel 1 goto missing
echo Report: "%ROOT%\diagnostics.txt"
if /i not "%~1"=="--no-pause" pause
exit /b 0
:missing
echo Installation incomplete. Close the game and run Install-SpireCoop.bat from a freshly extracted ZIP.
if /i not "%~1"=="--no-pause" pause
exit /b 1
