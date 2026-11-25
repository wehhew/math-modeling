@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 本脚本只在当前项目目录创建 .venv，并安装 requirements.txt。
echo 它不会申请管理员权限，也不会修改系统 Python。
echo 需要已安装 Python 3.10 到 3.12，并加入 PATH。
set /p OK=继续安装依赖并在 127.0.0.1:8765 启动? 输入 Y 继续:
if /I not "%OK%"=="Y" (
  echo 已取消。
  exit /b 1
)
py -3 -m venv .venv
if errorlevel 1 python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m mmsel.cli serve --host 127.0.0.1 --port 8765
