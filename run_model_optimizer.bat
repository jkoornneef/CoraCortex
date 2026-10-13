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

@echo Running model optimizer in preview mode...
"%~dp0.venv\Scripts\python.exe" -m src.llm.model_routing optimize --dry-run
if errorlevel 1 goto preview_failed

@echo This will now run the model optimizer in full mode.
@echo This will take several minutes depending on the number of models and the system's performance.
@echo Press any key to continue or close this window.
pause

@echo Running model optimizer in full mode...
"%~dp0.venv\Scripts\python.exe" -m src.llm.model_routing optimize --yes --vram-percent 85
if errorlevel 1 goto optimize_failed

"%~dp0.venv\Scripts\python.exe" -m src.llm.model_routing show
if errorlevel 1 goto show_failed
"%~dp0.venv\Scripts\python.exe" -m src.llm.model_routing verify
if errorlevel 1 goto verify_failed
@echo Model optimizer completed.
endlocal
exit /b 0

:preview_failed
@echo ERROR: Optimizer preview failed.
endlocal
exit /b 1

:optimize_failed
@echo ERROR: Optimizer failed. Existing plan was not displayed or verified as current.
endlocal
exit /b 1

:show_failed
@echo ERROR: Could not display the generated plan.
endlocal
exit /b 1

:verify_failed
@echo ERROR: Plan verification failed.
endlocal
exit /b 1