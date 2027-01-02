@echo off
setlocal
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PYEXE=%~dp0..\..\..\26_ECHO\.sim\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
echo ASTERIA   /   P1.12    Local G1 simulation
echo W  walk     A D  turn     S  stop     0 - 7  gesture     I J K L  push
echo 1/2 signal R/L  3/4 reach R/L  5 spread  6 lean  7 gather  Esc quit
set "MODE=--viewer --manual --seed 8212025"
if /i "%~1"=="--check" set "MODE=--unpaced --rehearse --seed 8212025"
if /i "%~1"=="--preset" set "MODE=--viewer --seed 8212025"
if /i "%~1"=="--hands" set "MODE=--viewer --seed 8232000"
if /i "%~1"=="--slope" set "MODE=--viewer --seed 8252011"
if /i "%~1"=="--triple" set "MODE=--viewer --seed 8222009"
if /i "%~1"=="--range" set "MODE=--viewer --seed 8263001 --policy range"
if /i "%~1"=="--ankle" set "MODE=--viewer --seed 8714000 --policy ankle"
"%PYEXE%" -B -u "%~dp0live112.py" %MODE%
if /i "%~1"=="--check" exit /b %errorlevel%
if errorlevel 1 pause
