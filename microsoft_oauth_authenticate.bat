@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
	echo Virtual environment not found. Run start_venv.bat first.
	exit /b 1
)

if not exist "src\main.py" (
	echo src\main.py not found. Run this file from the repository checkout.
	exit /b 1
)

rem No arguments  -> run the interactive browser consent flow.
rem Any arguments  -> forwarded, e.g.:
rem   microsoft_oauth_authenticate.bat --status
rem   microsoft_oauth_authenticate.bat --device-code
rem   microsoft_oauth_authenticate.bat --revoke
if "%~1"=="" (
	"%~dp0.venv\Scripts\python.exe" -m src.microsoft.oauth --authenticate
) else (
	"%~dp0.venv\Scripts\python.exe" -m src.microsoft.oauth %*
)
set "RC=%ERRORLEVEL%"
endlocal & exit /b %RC%