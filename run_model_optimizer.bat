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
"%~dp0.venv\Scripts\python.exe" -m src.llm.model_routing optimize

@echo Model optimizer run completed. 
@echo This will now run the model optimizer in full mode.
@echo This will take several minutes depending on the number of models and the system's performance.
@echo Press any key to continue or close this window.
pause

@echo Running model optimizer in full mode...
"%~dp0.venv\Scripts\python.exe" -m src.llm.model_routing optimize --yes
@echo Model optimizer run in full mode completed.
"%~dp0.venv\Scripts\python.exe" -m src.llm.model_routing show
"%~dp0.venv\Scripts\python.exe" -m src.llm.model_routing verify
@echo Model optimizer completed.

endlocal