"""Decide whether an existing project .venv can be reused. Never deletes it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SUPPORTED = {(3, 10), (3, 11), (3, 12)}


def venv_python(root: Path) -> Path:
    if sys.platform == "win32":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def classify(exists: bool, version: tuple[int, int] | None) -> str:
    if not exists:
        return "create"
    if version in SUPPORTED:
        return "reuse"
    return "stop"


def probe_version(exe: Path) -> tuple[int, int] | None:
    try:
        completed = subprocess.run(
            [str(exe), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    line = (completed.stdout or "").strip().splitlines()
    if not line:
        return None
    parts = line[-1].strip().split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        return None
    return int(parts[0]), int(parts[1])


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[0]).resolve() if args else Path(__file__).resolve().parents[1]
    exe = venv_python(root)
    action = classify(exe.is_file(), probe_version(exe) if exe.is_file() else None)
    print(action)
    if action == "stop":
        print("existing .venv is not Python 3.10, 3.11, or 3.12; it was not deleted", file=sys.stderr)
        return 12
    if action == "reuse":
        version = probe_version(exe)
        print(f"reuse {version[0]}.{version[1]} {exe}", file=sys.stderr)
        return 10
    print("no project .venv yet", file=sys.stderr)
    return 11


if __name__ == "__main__":
    raise SystemExit(main())
