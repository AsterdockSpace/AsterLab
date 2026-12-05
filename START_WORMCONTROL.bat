@echo off
rem Start wormcontrol, the gamepad console for the real robot. Arguments are passed on, e.g. START_WORMCONTROL.bat --touch
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\pythonw.exe" goto missing
start "" ".venv\Scripts\pythonw.exe" -m wormcontrol %*
exit /b 0
:missing
echo Run SETUP.bat first.
pause
exit /b 1
