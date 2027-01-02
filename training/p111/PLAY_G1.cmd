@echo off
setlocal
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PYEXE=%~dp0..\..\..\26_ECHO\.sim\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
if /i "%~1"=="--check" goto check
if /i "%~1"=="--preset" goto preset
if /i "%~1"=="--triple" goto triple
set "ARMS=full"
if /i "%~1"=="--adaptive" set "ARMS=adaptive"
if /i "%~1"=="--off" set "ARMS=off"
echo ASTERIA / G1 / P1.11     Local simulation only
echo W forward   A/D steer   S stop   0 reset gesture
echo 1/2 signal R/L   3/4 reach R/L   5 spread   6 lean   7 gather
echo I/K push X   J/L push Y   Esc exit
"%PYEXE%" -B -u "%~dp0live111.py" --viewer --manual --seed 6812253 --arms "%ARMS%"
goto done
:triple
"%PYEXE%" -B -u "%~dp0live111.py" --viewer --seed 6968105
goto done
:preset
"%PYEXE%" -B -u "%~dp0live111.py" --viewer --seed 6812253
goto done
:check
"%PYEXE%" -B -u "%~dp0live111.py" --seed 6812253 --rehearse --unpaced
exit /b %errorlevel%
:done
if errorlevel 1 pause
