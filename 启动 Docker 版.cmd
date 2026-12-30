@echo off
setlocal
cd /d "%~dp0"
if not exist ".env" (
  echo Create .env from .env.example first.
  pause
  exit /b 1
)
docker --context desktop-linux info >nul 2>&1
if errorlevel 1 (
  docker desktop start --timeout 120
  if errorlevel 1 goto failed
)
docker --context desktop-linux compose up -d --build --wait --wait-timeout 180
if errorlevel 1 goto failed
for /f "tokens=2 delims=:" %%P in ('docker --context desktop-linux compose port app 8765') do start "" "http://127.0.0.1:%%P"
exit /b 0
:failed
echo Unable to start EduMind. Check Docker Desktop and port 8765.
pause
exit /b 1
