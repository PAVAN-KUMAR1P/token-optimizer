@echo off
rem Stops the backend (port 8000) and the dashboard (port 5173) started by start.bat,
rem including their windows. Safe to run when nothing is running.

setlocal
echo Stopping Token-Efficient Prompt Optimizer...

call :killport 8000 Backend
call :killport 5173 Dashboard

rem close the windows opened by start.bat (if still open)
taskkill /FI "WINDOWTITLE eq TEPO Backend*" /T /F >nul 2>nul
taskkill /FI "WINDOWTITLE eq TEPO Frontend*" /T /F >nul 2>nul

ping -n 2 127.0.0.1 >nul
netstat -ano | findstr /R /C:":8000 .*LISTENING" /C:":5173 .*LISTENING" >nul
if not errorlevel 1 (
    echo [WARNING] A port is still in use. Close the remaining window by hand.
    endlocal
    exit /b 1
)
echo Stopped. Ports 8000 and 5173 are free.
endlocal
exit /b 0

:killport
set "FOUND="
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /R /C:":%1 .*LISTENING"') do (
    if not "%%p"=="0" (
        taskkill /F /T /PID %%p >nul 2>nul
        set "FOUND=1"
    )
)
if defined FOUND (echo   %2 on port %1 stopped.) else (echo   %2 was not running.)
exit /b 0
