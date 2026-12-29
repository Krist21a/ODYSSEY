@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "SIM=..\26_ECHO\.sim\Scripts\python.exe"
if not exist "%SIM%" set "SIM=python"
"%SIM%" -B p1\replay.py --check
if errorlevel 1 goto end
"%SIM%" -B checks\audit.py
:end
pause
