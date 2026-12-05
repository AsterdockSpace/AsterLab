@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" -m wormlab --acceptance
if errorlevel 1 goto failed
echo Offline acceptance passed. See outputs\acceptance_report.html
pause
exit /b 0
:missing
echo Run SETUP.bat first.
:failed
echo Check failed. See outputs and the message above.
pause
exit /b 1
