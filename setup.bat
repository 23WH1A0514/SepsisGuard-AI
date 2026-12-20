@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto verify
py -3.12 -c "import sys;sys.exit(sys.maxsize<2**32)" >nul 2>&1
if errorlevel 1 goto fallback
py -3.12 -m venv .venv
if errorlevel 1 goto fail
goto verify
:fallback
python -c "import sys;sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<2**32)" >nul 2>&1
if errorlevel 1 goto missing
python -m venv .venv
if errorlevel 1 goto fail
:verify
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys;sys.exit(sys.version_info[:2]!=(3,12) or sys.maxsize<2**32)"
if errorlevel 1 goto missing
"%PY%" -m pip install --only-binary=:all: -r verified_versions.txt
if errorlevel 1 goto fail
"%PY%" -m pip check
if errorlevel 1 goto fail
"%PY%" -c "import streamlit,shap,sklearn,plotly;from guard import load;from records import query;load('Snapshot');load('Restricted');query('SELECT id FROM predictions LIMIT 1')"
if errorlevel 1 goto fail
echo Setup complete. Run test_app.bat or run_app.bat.
exit /b 0
:missing
echo Install 64-bit Python 3.12 with its Windows launcher. Check README.md for old environments.
:fail
echo Setup failed. Review the first error above.
if not defined SG_BATCH pause
exit /b 1
