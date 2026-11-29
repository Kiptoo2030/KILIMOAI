@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%LocalAppData%\Python\pythoncore-3.14-64\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

if "%PYTHON%"=="python" (
	where python >nul 2>&1
	if errorlevel 1 (
		echo Python was not found. Install Python 3.9 or newer and try again.
		exit /b 1
	)
)

"%PYTHON%" -c "import flask, flask_sqlalchemy, pandas, sklearn, joblib" >nul 2>&1
if errorlevel 1 (
	"%PYTHON%" -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
	if errorlevel 1 exit /b 1
)

"%PYTHON%" train_model.py
if errorlevel 1 exit /b 1

"%PYTHON%" app.py
