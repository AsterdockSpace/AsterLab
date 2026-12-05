@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\pythonw.exe" goto missing
start "" ".venv\Scripts\pythonw.exe" -m wormlab
exit /b 0
:missing
echo Run SETUP.bat first.
pause
exit /b 1
