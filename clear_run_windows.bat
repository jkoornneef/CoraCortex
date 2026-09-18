cls
@echo off
@echo Clearing CoraCortex data and wiki directories
rmdir /S /Q L:\CoraCortex\data
rmdir /S /Q L:\CoraCortex\wiki
@echo Running CoraCortex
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

"%~dp0.venv\Scripts\python.exe" -m src.main
endlocal