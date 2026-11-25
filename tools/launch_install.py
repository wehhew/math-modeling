"""Install dependencies and start the local server.

The Windows .bat only chooses an interpreter and runs this file from the
project directory. Do not pass a quoted "%~dp0" into FOR /F: a trailing
backslash escapes the closing quote.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
from venv_reuse import classify, probe_version, venv_python

OFFICIAL_INDEX = "https://pypi.org/simple"


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def pip_command(venv_exe: Path, requirements: Path, official: bool) -> list[str]:
    command = [str(venv_exe), "-m", "pip", "install", "--timeout", "60", "--retries", "5"]
    if official:
        command.extend(["--index-url", OFFICIAL_INDEX])
    command.extend(["-r", str(requirements)])
    return command


def child_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def serve_command(exe: Path) -> list[str]:
    return [str(exe), "-m", "mmsel.cli", "serve", "--host", "127.0.0.1", "--port", "8765"]


def configure_stdio() -> None:
    """Emit UTF-8 even when the parent process did not set PYTHONUTF8."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def run_argv(argv: list[str], env: dict[str, str] | None = None, cwd: str | Path | None = None) -> int:
    """Run argv as a list. On Windows this quotes paths that contain spaces.

    The process-overlay function on Windows does not quote those paths, so a directory such as
    ``数模 工具`` was split and the original interpreter tried to open a
    nonexistent script. The parent waits for this one child. A start failure
    or a non-zero child status is returned as non-zero; Ctrl+C stops the child
    and returns 130.
    """
    if not argv or not str(argv[0]):
        return 1
    try:
        process = subprocess.Popen(
            list(argv),
            env=env if env is not None else child_env(),
            cwd=None if cwd is None else str(cwd),
        )
    except OSError:
        return 1
    try:
        code = process.wait()
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        return 130
    if code is None or code < 0:
        return 1
    return int(code)


def read_index_choice() -> str:
    print("直接回车：沿用上面显示的 pip 索引。")
    print("输入 P 再回车：这一次改用 " + OFFICIAL_INDEX + "。")
    print("超时 60 秒，重试 5 次。不会修改或删除 pip.ini。")
    print("Index choice: ", end="", flush=True)
    return sys.stdin.readline()


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    parser = argparse.ArgumentParser(description="Create or reuse .venv, install, and serve.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--root", default="")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else project_root()
    os.chdir(root)
    print("Selected interpreter:")
    print(sys.executable)
    print(".".join(str(part) for part in sys.version_info[:3]))
    exe = venv_python(root)
    action = classify(exe.is_file(), probe_version(exe) if exe.is_file() else None)
    print("venv_action=" + action)
    if action == "stop":
        print("已有 .venv 不是 Python 3.10、3.11 或 3.12，没有删除。")
        return 1
    if action == "create":
        create_cmd = [sys.executable, "-m", "venv", str(root / ".venv")]
        print("create_cmd=" + subprocess.list2cmdline(create_cmd))
        if not args.dry_run:
            subprocess.run(create_cmd, check=True, env=child_env())
    else:
        print("reuse_cmd=keep " + str(exe))
    requirements = root / "requirements.txt"
    print("pip_config=read-only")
    if exe.is_file() and not args.dry_run:
        subprocess.run([str(exe), "-m", "pip", "config", "list"], check=False, env=child_env())
    else:
        print("pip_config_skipped=venv python is not available until create finishes")
    choice = read_index_choice()
    official = choice.strip().upper() == "P"
    install = pip_command(exe, requirements, official=official)
    print("install_cmd=" + subprocess.list2cmdline(install))
    if args.dry_run:
        print("serve_cmd=" + subprocess.list2cmdline(serve_command(exe)))
        print("dry_run=1")
        return 0
    subprocess.run(install, check=True, env=child_env())
    return run_argv(serve_command(exe))


if __name__ == "__main__":
    raise SystemExit(main())
