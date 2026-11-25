@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
echo This script sets PYTHONUTF8=1 for the processes it starts.
echo It does not ask you to set that variable yourself, and it does not edit pip.ini.
echo It will not call the default python or py -3, so Python 3.14 is skipped.
echo Search order: 3.12, 3.11, 3.10, including uv python find. No new Python is installed.
echo.

set "PYEXE="
call :pick_py 3.12
if not defined PYEXE call :pick_uv 3.12
if not defined PYEXE call :pick_py 3.11
if not defined PYEXE call :pick_uv 3.11
if not defined PYEXE call :pick_py 3.10
if not defined PYEXE call :pick_uv 3.10

if not defined PYEXE (
  echo No Python 3.12, 3.11, or 3.10 was found. Python 3.14 will not be used.
  exit /b 1
)

echo.
echo Selected interpreter:
"%PYEXE%" -c "import sys; print(sys.executable); print(sys.version)"
if errorlevel 1 (
  echo The interpreter failed to start.
  exit /b 1
)

set "VACT="
for /f "delims=" %%A in ('"%PYEXE%" "%~dp0tools\venv_reuse.py" "%~dp0"') do set "VACT=%%A"
if /I "%VACT%"=="reuse" goto :have_venv
if /I "%VACT%"=="create" goto :make_venv
echo Existing .venv is not Python 3.10, 3.11, or 3.12. It was not deleted.
exit /b 1

:make_venv
echo Creating a new .venv with the interpreter above.
"%PYEXE%" -m venv "%~dp0.venv"
if errorlevel 1 exit /b 1

:have_venv
set "VENVPY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENVPY%" (
  echo .venv\Scripts\python.exe is missing. .venv was not deleted.
  exit /b 1
)
echo.
echo Virtual environment Python:
"%VENVPY%" -c "import sys; print(sys.executable); print(sys.version)"
echo.
echo Read-only pip index configuration. This does not change or delete pip.ini.
"%VENVPY%" -m pip config list
echo.
echo Press P and Enter to use https://pypi.org/simple for this run only.
echo Press Enter to keep the index shown above.
echo Install timeout is 60 seconds and retries is 5.
set "IDX="
set /p IDX=Index choice:
set "IDXARGS=--timeout 60 --retries 5"
if /I "%IDX%"=="P" set "IDXARGS=--index-url https://pypi.org/simple --timeout 60 --retries 5"
echo.
echo Running pip install %IDXARGS% -r requirements.txt
"%VENVPY%" -m pip install %IDXARGS% -r "%~dp0requirements.txt"
if errorlevel 1 exit /b 1
"%VENVPY%" -m mmsel.cli serve --host 127.0.0.1 --port 8765
exit /b %errorlevel%

:pick_py
set "CAND="
for /f "delims=" %%I in ('py -%1 -c "import sys; print(sys.executable)" 2^>nul') do set "CAND=%%I"
if not defined CAND exit /b 0
call :accept "%CAND%"
exit /b 0

:pick_uv
set "CAND="
for /f "delims=" %%I in ('uv python find %1 2^>nul') do set "CAND=%%I"
if not defined CAND exit /b 0
call :accept "%CAND%"
exit /b 0

:accept
if defined PYEXE exit /b 0
set "TRY=%~1"
"%TRY%" -c "import sys; raise SystemExit(0 if sys.version_info[:2] in ((3, 12), (3, 11), (3, 10)) else 1)" >nul 2>&1
if errorlevel 1 exit /b 0
set "PYEXE=%TRY%"
exit /b 0
