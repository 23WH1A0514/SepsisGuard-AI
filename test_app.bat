@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" call setup.bat
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -u test_guard.py
if errorlevel 1 goto fail
if not defined SG_BATCH pause
exit /b 0
:fail
echo Test failed. Check README.md.
if not defined SG_BATCH pause
exit /b 1
