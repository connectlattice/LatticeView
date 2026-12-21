@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist "..\LatticeView_v120_alpha\.venv\Scripts\python.exe" set "PY=..\LatticeView_v120_alpha\.venv\Scripts\python.exe"
if exist "..\LatticeView_v130_alpha\.venv\Scripts\python.exe" set "PY=..\LatticeView_v130_alpha\.venv\Scripts\python.exe"
if exist "..\LatticeView_v140_alpha\.venv\Scripts\python.exe" set "PY=..\LatticeView_v140_alpha\.venv\Scripts\python.exe"
if exist "..\LatticeView_v141_alpha\.venv\Scripts\python.exe" set "PY=..\LatticeView_v141_alpha\.venv\Scripts\python.exe"
if exist "..\LatticeView_v142_alpha\.venv\Scripts\python.exe" set "PY=..\LatticeView_v142_alpha\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import PySide6,pyvista,pyvistaqt,pymatgen,numpy,scipy"
if errorlevel 1 (
  echo Dependencies are not available in the selected Python.
  echo Create and activate a virtual environment, then install requirements:
  echo py -3.12 -m venv .venv
  echo .venv\Scripts\activate
  echo python -m pip install -r requirements.txt
  exit /b 1
)
if /I "%~1"=="test" goto checks
if /I "%~1"=="desktop" goto desktop
if /I "%~1"=="field" goto field
"%PY%" main.py
exit /b %errorlevel%
:checks
"%PY%" -m unittest discover -s tests -v
exit /b %errorlevel%
:desktop
"%PY%" validate_workspace.py
exit /b %errorlevel%
:field
"%PY%" validate_field_desktop.py
exit /b %errorlevel%
