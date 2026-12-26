@echo off
setlocal
cd /d "%~dp0"
echo Starting ReID. The first build can take several minutes.
docker compose up --build --detach --wait
if errorlevel 1 (
  echo Check Docker Desktop and make sure port 8080 is available.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8080
start "" "http://127.0.0.1:8080"
