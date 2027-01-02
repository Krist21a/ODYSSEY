@echo off
setlocal
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PYEXE=%~dp0..\..\..\26_ECHO\.sim\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
echo ASTERIA   /   P1.13    Local G1 simulation
echo W  walk     A D  turn     S  stop     0 - 7  gesture     I J K L  push
echo 1/2 signal R/L  3/4 reach R/L  5 spread  6 lean  7 gather  Esc quit
set "MODE=--viewer --manual --seed 9113001"
if /i "%~1"=="--check" set "MODE=--unpaced --rehearse --seed 9113001"
if /i "%~1"=="--preset" set "MODE=--viewer --seed 9113019"
if /i "%~1"=="--hands" set "MODE=--viewer --seed 9133012"
if /i "%~1"=="--slope" set "MODE=--viewer --seed 9153011"
if /i "%~1"=="--triple" set "MODE=--viewer --seed 9123000"
if /i "%~1"=="--height" set "MODE=--viewer --seed 9164007 --policy height"
if /i "%~1"=="--burst" set "MODE=--viewer --seed 9173005"
if /i "%~1"=="--transfer" set "MODE=--viewer --seed 9760000 --policy transfer"
if /i "%~1"=="--rapid" set "MODE=--viewer --seed 9573000 --policy rapid"
"%PYEXE%" -B -u "%~dp0live113.py" %MODE%
if /i "%~1"=="--check" exit /b %errorlevel%
if errorlevel 1 pause
