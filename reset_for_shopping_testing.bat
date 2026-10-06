@echo off
REM ============================================================================
REM  reset_for_shopping_testing.bat  --  clear shopping-state pollution before a
REM                                      fresh human test session
REM
REM  WHY THIS EXISTS
REM  ---------------
REM  The shopping orchestrator persists its own decisions and shortlist state in
REM  `data\shopping.db`, and the conversation layer reuses past turns from
REM  `data\conversations.db`.  If either is left in place, the next test can
REM  inherit stale requirements, candidate pools, and prior answers instead of
REM  starting from a blank slate.
REM
REM  WHAT IT CLEARS
REM  -------------
REM  - data\shopping.db  (sessions, candidates, offers, research log)
REM  - data\conversations.db  (dialogue context and prior shopping answers)
REM  - route/geo/weather caches  (force the next run to re-fetch live data)
REM
REM  WHAT IT KEEPS
REM  -------------
REM  - memory.md and memory.json are intentionally left alone. They are durable
REM    user-state files, not shopping-test scaffolding.
REM  - model_profiles.json and other long-lived app data are left alone unless
REM    they are specifically part of the shopping test scenario.
REM
REM  Deleting moves to data\_trash\<timestamp>\ rather than removing, so a
REM  mistaken run is recoverable. Nothing here is irreversible.
REM ============================================================================

setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run start_venv.bat first.
    exit /b 1
)

echo.
echo CoraCortex -- reset for a shopping testing session
echo.

REM ---------------------------------------------------------------------------
REM  1. Safety net: nothing running may still hold these files open.
REM ---------------------------------------------------------------------------
tasklist /FI "IMAGENAME eq python.exe" 2>nul | find /I "python.exe" >nul
if not errorlevel 1 (
    echo   [!] A python.exe process is running.
    echo       Stop the app before continuing, or the files stay locked.
    echo.
    set /p answer="  Continue anyway? [y/N] "
    if /I not "!answer!"=="y" (
        echo   Aborted. Nothing was changed.
        exit /b 1
    )
    echo.
)

REM ---------------------------------------------------------------------------
REM  2. Build the timestamped trash folder.
REM ---------------------------------------------------------------------------
for /f "tokens=1-6 delims=/:. " %%a in ("%date% %time%") do set STAMP=%%a%%b%%c_%%d%%e%%f
set STAMP=%STAMP: =%
if "%STAMP%"=="" set STAMP=%RANDOM%
set TRASH=data\_trash\%STAMP%
if not exist "data\_trash" mkdir "data\_trash" >nul 2>&1
mkdir "!TRASH!" >nul 2>&1

echo   Moving shopping test state to:
echo     !TRASH!
echo.

REM ---------------------------------------------------------------------------
REM  3. Trash the shopping state and the live caches that would otherwise keep
REM     earlier product decisions and fetched data alive across reruns.
REM ---------------------------------------------------------------------------
call :trash "data\shopping.db"
call :trash "data\shopping.db-wal"
call :trash "data\shopping.db-shm"
call :trash "data\conversations.db"
call :trash "data\conversations.db-wal"
call :trash "data\conversations.db-shm"
call :trash "data\route_cache.json"
call :trash "data\geo_cache.json"
call :trash "data\weather_cache.json"

echo.
echo Done.  Recoverable from:
echo   !TRASH!
echo.
echo NEXT:
echo   1. .\start_venv.bat
echo   2. .\.venv\Scripts\python.exe -m src.main
echo   3. Run a fresh shopping prompt such as: "Help me find a laptop under $1200"
echo   4. Confirm the new run does not reuse the previous shortlist or prior
      echo      shopping answers.
echo.

goto :eof

:trash
if exist "%~1" (
    move "%~1" "!TRASH!\" >nul 2>&1
    echo     %~1
)
exit /b 0
