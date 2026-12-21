@echo off
setlocal
cd /d "%~dp0"
call run_alpha.bat
if errorlevel 1 (
  echo LatticeView could not start or closed with an error.
  echo For setup steps, open README.txt in this folder.
  pause
)
