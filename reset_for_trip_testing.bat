@echo off
REM ============================================================================
REM  reset_for_testing.bat  --  clear app state before a human test session
REM
REM  WHAT IT CLEARS, and why
REM  ------------------------
REM  Trip state (trip_plans.db, trips.db, wiki/travel/*)
REM      The trip-page writer creates ONE wiki page per plan() call, keyed on
REM      plan_id. Nothing ever removes them. This repo currently holds 1,014 of
REM      them from earlier sessions. Left in place they are noise at best and
REM      context pollution at worst -- the wiki is searched on synthesis.
REM
REM  Conversation (conversations.db)
REM      Old turns are re-read as context, including the fabricated Baltimore /
REM      National Mall / Liaison Capitol Hill answers from before the fixes.
REM      Those are the exact contamination that made the planner invent places.
REM
REM  memory.md  -- kept. It is your durable memory, not test scaffolding.
REM  memory.json -- kept, but VERIFIED clean (agent_name / currency / timezone).
REM
REM  WHAT IT NEVER TOUCHES
REM  ---------------------
REM  exits.db (8.7 MB, 883 I-95 exits)   the corpus under test; re-importing
REM                                        hits a third-party site for ~15 min
REM  chroma.db, metadata.db              the knowledge base
REM  calendar.db, todos.db, goals.db     your real data
REM  google_tokens.json, microsoft_tokens.json   OAuth tokens
REM  route_cache.json, geo_cache.json    caches -- CLEAR these to force a real
REM                                        Nominatim/OSRM fetch on the first run
REM  model_profiles.json                 tool-calling probe results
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
echo CoraCortex -- reset for a testing session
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

echo   Moving test state to:
echo     !TRASH!
echo.

REM ---------------------------------------------------------------------------
REM  3. Trash helper.
REM ---------------------------------------------------------------------------
call :trash "data\trip_plans.db"
call :trash "data\trips.db"
call :trash "data\conversations.db"
call :trash "data\wiki_snapshot.txt"

REM WARNING: trip-preferences.md MUST survive, and the glob below used to eat it.
REM "wiki\travel\trip-*.md" matches "trip-preferences.md" because the name
REM starts with "trip-". So every reset silently moved away the traveller's
REM standing dislikes ("avoids Cici's") -- the memory of every rejection they
REM have ever given -- and the next plan started from zero. Recoverable from
REM the trash folder, but the rejections stop applying until it is put back.
REM It is pulled out first here and restored at the end.
if exist "wiki\travel\trip-preferences.md" (
    move "wiki\travel\trip-preferences.md" "!TRASH!\trip-preferences.md" >nul 2>&1
)

REM The per-trip wiki pages. IF EXIST does not glob, so this is driven by the
REM MOVE failing: if there were none to move, nothing lands in the trash and
REM the directory is left exactly as it was.
mkdir "!TRASH!\wiki_travel" >nul 2>&1
move "wiki\travel\trip-*.md" "!TRASH!\wiki_travel\" >nul 2>&1
if exist "!TRASH!\wiki_travel" (
    for /f %%c in ('dir /b /a-d "!TRASH!\wiki_travel" 2^>nul ^| find /c /v ""') do (
        if %%c gtr 0 echo     wiki\travel\trip-*.md  -^! %%c computed
    )
)

REM Any OTHER travel page (e.g. one written by the old auto-promote path, which
REM propose_wiki_write produced as travel\<route-slug>.md and which trip-*.md
REM does NOT match). Auto-promotion of travel pages is disabled as of
REM 2026-10-04, so none should be created now -- this only clears any left by
REM an earlier run, so a stale one cannot leak into the next plan as context.
REM
REM trip-preferences.md MUST survive: it holds the traveller's standing
REM dislikes ("avoids Cici's"), and sweeping it up would silently reset every
REM rejection they have ever given. Compared with a plain "if /i" on the name --
REM a piped findstr/find guard was tried first and did not reliably block the
REM move inside the loop.
for %%f in ("wiki\travel\*.md") do (
    if /i "%%~nxf"=="trip-preferences.md" (
        echo     wiki\travel\%%~nxf  -- KEPT, standing preferences
    ) else (
        move "%%f" "!TRASH!\wiki_travel\" >nul 2>&1
    )
)

REM Put the standing preferences back. They were only ever moved aside so the
REM trip-*.md glob above could not swallow them.
if exist "!TRASH!\trip-preferences.md" (
    move "!TRASH!\trip-preferences.md" "wiki\travel\trip-preferences.md" >nul 2>&1
    echo     wiki\travel\trip-preferences.md  -- restored
)

REM ---------------------------------------------------------------------------
REM  4. Caches, so the first run proves the live fetch actually works.
REM     This is the "create holes in the data" you asked for -- holes in the
REM     CACHE, not in the 883-exit corpus. Nominatim and OSRM both get hit for
REM     real on the first plan, which is the point of a live test.
REM ---------------------------------------------------------------------------
call :trash "data\route_cache.json"
call :trash "data\geo_cache.json"

echo.
echo Done.  Recoverable from:
echo   !TRASH!
echo.
echo NEXT:
echo   1. .\start_venv.bat
echo   2. .\.venv\Scripts\python.exe -m src.main
echo   3. Ask:  "Plan me a drive from Washington DC to Miami FL on 2027-02-10"
echo      (Expect three ranking calls -- hotels, attractions, restaurants.
echo       15-25s total.  That is the app working, not hanging.)
echo   4. Then follow notes\road_trip_human_test_guide.md, Stage 7.
echo.
goto :eof

:trash
if exist "%~1" (
    move "%~1" "!TRASH!\" >nul 2>&1
    echo     %~1
)
exit /b 0
