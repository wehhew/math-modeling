#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "本脚本不使用未核验版本的默认 python。只接受 3.12、3.11 或 3.10。"
echo "它不会使用 sudo，也不会安装新的 Python。"
pick=""
for cand in python3.12 python3.11 python3.10; do
  if command -v "$cand" >/dev/null 2>&1; then
    ver="$("$cand" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    case "$ver" in
      3.12|3.11|3.10) pick="$cand"; break ;;
    esac
  fi
done
if [[ -z "$pick" ]]; then
  echo "没有找到 Python 3.12、3.11 或 3.10。"
  exit 1
fi
echo "选中：$("$pick" -c 'import sys; print(sys.executable); print(sys.version)')"
read -r -p "用这个解释器在本目录创建 .venv 并启动？输入 Y 继续：" OK
if [[ "${OK}" != "Y" && "${OK}" != "y" ]]; then
  echo "已取消。"
  exit 1
fi
"$pick" -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
exec ./.venv/bin/python -m mmsel.cli serve --host 127.0.0.1 --port 8765
