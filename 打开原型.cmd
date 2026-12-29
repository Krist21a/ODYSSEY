@echo off
setlocal
chcp 65001 > nul
set "APP=D:\仿真环境\davinci-chole-m0\tools\blender-4.5.18-windows-x64\blender.exe"
if exist "%APP%" goto localblender
start "" "%~dp0blender\ASTERIA_ODY01.blend"
exit /b
:localblender
start "" "%APP%" "%~dp0blender\ASTERIA_ODY01.blend"
