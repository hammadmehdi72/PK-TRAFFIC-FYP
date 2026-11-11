@echo off
REM PK-Traffic live detector - double-click this file.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run: making a Python environment. This takes a few minutes...
  py -3 -m venv .venv || python -m venv .venv
  if errorlevel 1 ( echo Python 3.10-3.12 is not installed. Install it from python.org and try again. & pause & exit /b 1 )
)
if not exist ".venv\installed.flag" (
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 ( echo Install failed. Check the internet and try again. & pause & exit /b 1 )
  echo ok> ".venv\installed.flag"
)
echo Starting the dashboard. A browser tab will open. Close this window to stop it.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
