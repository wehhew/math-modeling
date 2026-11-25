#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
echo "PYTHONUTF8=1 is set for this script. You do not need to export it yourself."
echo "Only Python 3.12, 3.11, or 3.10 is accepted. No new Python is installed."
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
  echo "No Python 3.12, 3.11, or 3.10 was found."
  exit 1
fi
echo "Selected: $("$pick" -c 'import sys; print(sys.executable); print(sys.version)')"
action="$("$pick" tools/venv_reuse.py "$PWD" | tail -n 1)"
if [[ "$action" != "create" && "$action" != "reuse" ]]; then
  echo "Existing .venv is not Python 3.10, 3.11, or 3.12. It was not deleted."
  exit 1
fi
if [[ "$action" == "create" ]]; then
  echo "Creating a new .venv."
  "$pick" -m venv .venv
else
  echo "Reusing the existing .venv."
fi
venv_py="./.venv/bin/python"
echo "Read-only pip index configuration. pip.ini is not modified."
"$venv_py" -m pip config list || true
echo "Press P and Enter to use https://pypi.org/simple for this run only."
echo "Press Enter to keep the index above. Timeout 60s, retries 5."
read -r -p "Index choice: " IDX
idx_args=(--timeout 60 --retries 5)
if [[ "${IDX}" == "P" || "${IDX}" == "p" ]]; then
  idx_args=(--index-url https://pypi.org/simple --timeout 60 --retries 5)
fi
echo "Running: $venv_py -m pip install ${idx_args[*]} -r requirements.txt"
"$venv_py" -m pip install "${idx_args[@]}" -r requirements.txt
exec "$venv_py" -m mmsel.cli serve --host 127.0.0.1 --port 8765
