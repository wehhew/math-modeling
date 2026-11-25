@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
echo 本脚本不会调用默认的 python，也不会调用 py -3。
echo 若默认解释器是 Python 3.14，它会被跳过，不会用来创建虚拟环境。
echo 只在已经安装的 3.12、3.11、3.10 里选择，顺序是 3.12、3.11、3.10。
echo 不会安装新的 Python，也不会申请管理员权限。
echo.

set "PYEXE="
call :pick_py 3.12
if not defined PYEXE call :pick_uv 3.12
if not defined PYEXE call :pick_py 3.11
if not defined PYEXE call :pick_uv 3.11
if not defined PYEXE call :pick_py 3.10
if not defined PYEXE call :pick_uv 3.10

if not defined PYEXE (
  echo 没有找到 Python 3.12、3.11 或 3.10。
  echo 请安装其中一个后再运行。本脚本不会改用 Python 3.14。
  exit /b 1
)

echo.
echo 选中的解释器：
"%PYEXE%" -c "import sys; print(sys.executable); print(sys.version)"
if errorlevel 1 (
  echo 解释器无法启动。
  exit /b 1
)
echo venv、pip 和网页服务都会使用这个解释器生成的项目内 .venv\Scripts\python.exe。
echo.
set /p OK=继续在本目录创建 .venv 并启动? 输入 Y 继续:
if /I not "%OK%"=="Y" (
  echo 已取消。
  exit /b 1
)

"%PYEXE%" -m venv "%~dp0.venv"
if errorlevel 1 exit /b 1
"%~dp0.venv\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 exit /b 1
"%~dp0.venv\Scripts\python.exe" -m mmsel.cli serve --host 127.0.0.1 --port 8765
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
