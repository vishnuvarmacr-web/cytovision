@echo off
rem CYTOVISION launcher: double-click to start the dashboard and open it in the browser.
rem Close this window (or press Ctrl+C) to stop the app.
title CYTOVISION dashboard
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [CYTOVISION] The virtual environment .venv was not found in:
    echo     %CD%
    echo Create it first - see README.md, section "Quick start".
    pause
    exit /b 1
)

rem Already running? Then just open the browser instead of starting a second copy.
netstat -ano | findstr /r /c:":8501 .*LISTENING" >nul
if %errorlevel%==0 (
    echo [CYTOVISION] Already running - opening http://localhost:8501
    start "" http://localhost:8501
    exit /b 0
)

rem Open the browser as soon as the server answers (checked once a second, up to 60 s).
start "" /b powershell -NoProfile -WindowStyle Hidden -Command ^
  "for ($i = 0; $i -lt 60; $i++) { try { Invoke-WebRequest http://localhost:8501/_stcore/health -UseBasicParsing -TimeoutSec 1 | Out-Null; Start-Process 'http://localhost:8501'; break } catch { Start-Sleep -Seconds 1 } }"

echo [CYTOVISION] Starting the dashboard at http://localhost:8501 ...
echo [CYTOVISION] Keep this window open while you use the app. Close it to stop.
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501
pause
