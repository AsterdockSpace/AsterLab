@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
python -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements-lock.txt
if errorlevel 1 goto failed
echo Setup complete. Run START.bat.
pause
exit /b 0
:failed
echo Setup failed. Python 3.12+ x64 and internet access are required.
pause
exit /b 1
