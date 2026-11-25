@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0."
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
echo PYTHONUTF8=1 is set for this process. pip.ini is not modified.
echo Default python and py -3 are not used, so Python 3.14 is skipped.
echo Search order: 3.12, 3.11, 3.10, then uv. No new Python is installed.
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

echo Selected interpreter:
"%PYEXE%" -c "import sys; print(sys.executable); print(sys.version)"
if errorlevel 1 exit /b 1
"%PYEXE%" tools\launch_install.py
set "RC=%ERRORLEVEL%"
exit /b %RC%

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
