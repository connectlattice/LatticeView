@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title LatticeView build
set "ENVPY=%CD%\.buildenv\Scripts\python.exe"
set "EXE=%CD%\dist\LatticeView\LatticeView.exe"
set "ZIP=LatticeView_1.4.3_alpha_Windows_Portable.zip"
set "SETUP=installer\LatticeView_1.4.3_alpha_Setup.exe"
if /I "%~1"=="cn" set "PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

echo.
echo [1/6] Looking for 64-bit Python 3.12 or 3.13
if exist "%ENVPY%" goto packages
set "PYCMD="
py -3.12 -c "import struct,sys; sys.exit(struct.calcsize('P')!=8)" >nul 2>&1
if not errorlevel 1 set "PYCMD=py -3.12"
if defined PYCMD goto makeenv
py -3.13 -c "import struct,sys; sys.exit(struct.calcsize('P')!=8)" >nul 2>&1
if not errorlevel 1 set "PYCMD=py -3.13"
if defined PYCMD goto makeenv
python -c "import struct,sys; sys.exit(struct.calcsize('P')!=8 or sys.version_info[:2] not in ((3,12),(3,13)))" >nul 2>&1
if not errorlevel 1 set "PYCMD=python"
if defined PYCMD goto makeenv
echo Python 3.12 or 3.13 was not found.
echo Install 64-bit Python 3.12 from https://www.python.org/downloads/ and run this again.
goto fail

:makeenv
echo Using %PYCMD%
%PYCMD% -m venv .buildenv
if errorlevel 1 goto fail

:packages
echo.
echo [2/6] Installing packages. The first time this downloads several hundred MB.
"%ENVPY%" -m pip install -r requirements-build.txt
if errorlevel 1 goto pipfail

"%ENVPY%" tools\release_files.py notices
if errorlevel 1 goto fail

echo.
echo [3/6] Testing the calculations
"%ENVPY%" -W ignore -m unittest discover -s tests
if errorlevel 1 goto fail

echo.
echo [4/6] Building LatticeView.exe. This takes several minutes.
if exist "dist\LatticeView" rmdir /s /q "dist\LatticeView"
if exist "dist\LatticeView" goto locked
"%ENVPY%" -m PyInstaller --noconfirm --clean --log-level WARN LatticeView.spec
if errorlevel 1 goto fail
if not exist "%EXE%" goto fail

echo.
echo [5/6] Testing the finished program. A window opens and closes by itself.
if exist selftest.txt del selftest.txt
start "" /wait "%EXE%" --selftest "%CD%\selftest.txt"
set "CODE=%ERRORLEVEL%"
if not exist selftest.txt goto noreport
type selftest.txt
if not "%CODE%"=="0" goto testfail

echo.
echo [6/6] Packing
if exist "%ZIP%" del "%ZIP%"
"%SystemRoot%\System32\tar.exe" -a -c -f "%ZIP%" -C dist LatticeView
if errorlevel 1 echo The portable ZIP could not be made. The program itself is fine.
if exist "%SETUP%" del "%SETUP%"
set "ISCC="
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not defined ISCC goto noinno
"%ISCC%" /Q LatticeView.iss
if errorlevel 1 goto innofail
goto done

:noinno
echo Inno Setup 6 was not found, so no installer was made.
echo Get it from https://jrsoftware.org/isdl.php and run this script again.
goto done
:innofail
echo The installer could not be made. The program and the portable ZIP are ready.

:done
echo.
echo ============================================================
echo BUILD FINISHED
echo Program    %EXE%
if exist "%ZIP%" echo Portable   %CD%\%ZIP%
if defined ISCC if exist "%SETUP%" echo Installer  %CD%\%SETUP%
echo.
echo Checksums, also saved in SHA256SUMS.txt
"%ENVPY%" tools\release_files.py checksums "%SETUP%" "%ZIP%"
echo ============================================================
pause
exit /b 0

:pipfail
echo.
echo The download failed. If your connection to pypi.org is slow, run:
echo     build_exe.bat cn
goto fail
:locked
echo Close LatticeView and any Explorer window showing the dist folder, then run this again.
goto fail
:noreport
echo The program closed before writing its report.
echo See %LOCALAPPDATA%\LatticeView\latticeview.log
goto fail
:testfail
echo The program was built, but one of its checks failed. See the report above.
:fail
echo.
echo BUILD STOPPED. Copy the text above and send it for help.
pause
exit /b 1
