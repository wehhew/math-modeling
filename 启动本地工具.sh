#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
echo "PYTHONUTF8=1 is set for this process. pip.ini is not modified."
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
exec "$pick" tools/launch_install.py
