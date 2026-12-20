@echo off
setlocal
set "SEPSISGUARD_LOCAL_HISTORY=1"
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" call setup.bat
if errorlevel 1 exit /b 1
powershell.exe -NoProfile -Command "try { if ((Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8501/_stcore/health).Content -eq 'ok') { exit 0 } } catch {} exit 1"
if not errorlevel 1 (
  start "" "http://127.0.0.1:8501"
  exit /b 0
)
if not exist "models\results.json" (
  echo Missing model results. Check the repository files and README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless false
if errorlevel 1 pause
