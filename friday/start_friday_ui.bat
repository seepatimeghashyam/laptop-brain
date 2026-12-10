@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

set "PY="
where python >nul 2>nul && set "PY=python"
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  echo Python was not found on PATH. Install Python 3.10+ and try again.
  pause
  exit /b 1
)

%PY% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
  echo FRIDAY needs Python 3.10 or newer. Found:
  %PY% --version
  pause
  exit /b 1
)

%PY% -c "import ollama" >nul 2>nul
if errorlevel 1 (
  echo Missing the ollama Python package. From the repo root run: pip install -r requirements.txt
  pause
  exit /b 1
)

%PY% -c "import pyttsx3" >nul 2>nul
if errorlevel 1 echo [note] pyttsx3 is not installed - replies will be text only.

echo.
echo Starting FRIDAY orb UI at http://127.0.0.1:8765/
echo Leave this window open. Press Ctrl+C to stop.
echo.
%PY% friday_ui.py
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo FRIDAY stopped with exit code %CODE%.
pause
