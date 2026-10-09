@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
	echo Virtual environment not found. Run start_venv.bat first.
	exit /b 1
)

if not exist "src\cli.py" (
	echo src\cli.py not found. Run this file from the repository checkout.
	exit /b 1
)

rem No arguments = interactive chat (src/cli.py main() defaults to `chat`).
rem Other commands: cora.bat plugins list-plugins, cora.bat kb status,
rem                 cora.bat chat --once "...", cora.bat chat --help
"%~dp0.venv\Scripts\python.exe" -m src.cli %*
endlocal
