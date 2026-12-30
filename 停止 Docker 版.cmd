@echo off
setlocal
cd /d "%~dp0"
docker --context desktop-linux compose stop
if errorlevel 1 pause
