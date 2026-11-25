#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "本脚本只在当前项目目录创建 .venv，并安装 requirements.txt。"
echo "它不会使用 sudo，也不会修改系统 Python。"
echo "需要已经安装 Python 3.10 到 3.12。"
read -r -p "继续安装依赖并在 127.0.0.1:8765 启动？输入 Y 继续：" OK
if [[ "${OK}" != "Y" && "${OK}" != "y" ]]; then
  echo "已取消。"
  exit 1
fi
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -r requirements.txt
exec python -m mmsel.cli serve --host 127.0.0.1 --port 8765
