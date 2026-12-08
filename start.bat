@echo off
rem Starts the FastAPI backend (port 8000) and the React dashboard (port 5173)
rem in two separate windows, waits until the models are loaded, then opens the dashboard.
rem   start.bat            start both and open the browser
rem   start.bat nobrowser  start both without opening the browser
rem Stop everything with stop.bat.

setlocal
cd /d "%~dp0"
title TEPO launcher

set "PY=%TEPO_PYTHON%"
if "%PY%"=="" set "PY=%USERPROFILE%\.venvs\aiml\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Python not found at "%PY%".
    echo Create the virtual environment first ^(see README.md, Setup^) or set TEPO_PYTHON.
    pause
    exit /b 1
)
where npm >nul 2>nul
if errorlevel 1 (
    echo [ERROR] npm not found. Install Node.js from https://nodejs.org
    pause
    exit /b 1
)
if not exist "models\trained_models\02_compress_model\model\config.json" (
    echo [WARNING] models\trained_models\02_compress_model\model\ not found: the backend will start but cannot optimize.
)

if not exist "app\frontend\node_modules" (
    echo Installing frontend packages ^(first run only^)...
    pushd app\frontend
    call npm install
    popd
)

rem ---- backend
netstat -ano | findstr /R /C:":8000 .*LISTENING" >nul
if not errorlevel 1 (
    echo Backend is already running on port 8000.
) else (
    echo Starting backend on http://127.0.0.1:8000 ...
    start "TEPO Backend" /D "%~dp0backend" cmd /k ""%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
)

rem ---- frontend
netstat -ano | findstr /R /C:":5173 .*LISTENING" >nul
if not errorlevel 1 (
    echo Dashboard is already running on port 5173.
) else (
    echo Starting dashboard on http://localhost:5173 ...
    start "TEPO Frontend" /D "%~dp0app\frontend" cmd /k "npm run dev"
)

rem ---- wait for the models to load (up to about 2 minutes)
rem The backend only binds port 8000 after its models are loaded. A cold start
rem (first run, or after a reboot clears the disk cache) can take several minutes.
echo Waiting for the models to load. The first start takes a few minutes...
set /a TRIES=0
:wait
curl -s -f http://127.0.0.1:8000/api/health >nul 2>nul
if not errorlevel 1 goto ready
set /a TRIES+=1
if %TRIES% geq 300 (
    echo.
    echo [ERROR] Backend still not ready after 10 minutes.
    echo         Check the "TEPO Backend" window for errors.
    pause
    exit /b 1
)
set /a SHOW=TRIES %% 15
if %SHOW%==0 (
    set /a SECS=TRIES*2
    call echo   still loading... %%SECS%%s
)
ping -n 3 127.0.0.1 >nul
goto wait

:ready
echo.
curl -s http://127.0.0.1:8000/api/health
echo.
echo.
echo Ready.
echo   Dashboard : http://localhost:5173
echo   API docs  : http://127.0.0.1:8000/docs
echo   Extension : reload it in chrome://extensions, then refresh ChatGPT
echo Run stop.bat to stop both.
if /i not "%~1"=="nobrowser" start "" http://localhost:5173
endlocal
exit /b 0
