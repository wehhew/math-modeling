"""依赖文件能被 GBK 的 pip 读入；启动器不把目录结尾反斜杠送进 FOR /F。"""

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tools.venv_reuse import classify, main, probe_version, venv_python

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENT_FILES = ("requirements.txt", "requirements.lock.txt", "requirements-dev.txt")


def cmd_argv(command: str) -> tuple[list[str], bool]:
    """Parse a command the way FOR /F's child cmd treats backslash-quote.

    A backslash immediately before a closing quote keeps the quote open.
    That is the failure seen when "%~dp0" expands to a path ending in \\.
    """
    argv: list[str] = []
    buf: list[str] = []
    in_quote = False
    index = 0
    while index < len(command):
        char = command[index]
        if char == "\\" and index + 1 < len(command) and command[index + 1] == '"':
            buf.append('"')
            index += 2
            continue
        if char == '"':
            in_quote = not in_quote
            index += 1
            continue
        if char == " " and not in_quote:
            if buf:
                argv.append("".join(buf))
                buf = []
            index += 1
            continue
        buf.append(char)
        index += 1
    if buf:
        argv.append("".join(buf))
    return argv, in_quote


def test_requirements_have_no_bom_and_open_as_gbk():
    for name in REQUIREMENT_FILES:
        raw = (ROOT / name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        raw.decode("ascii")
        with (ROOT / name).open("r", encoding="gbk") as handle:
            text = handle.read()
        assert "numpy" in text or name == "requirements-dev.txt"


def test_venv_reuse_does_not_delete(tmp_path: Path):
    assert classify(False, None) == "create"
    assert classify(True, (3, 11)) == "reuse"
    assert classify(True, (3, 12)) == "reuse"
    assert classify(True, (3, 10)) == "reuse"
    assert classify(True, (3, 14)) == "stop"
    assert classify(True, None) == "stop"
    assert main([str(tmp_path)]) == 11
    script = (ROOT / "tools" / "venv_reuse.py").read_text(encoding="ascii")
    assert "unlink" not in script and "rmtree" not in script and "pip.ini" not in script


def test_platform_venv_path_and_probe_parses_311(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import tools.venv_reuse as reuse

    monkeypatch.setattr(reuse.sys, "platform", "win32")
    windows_root = Path(r"C:\Users\86138\桌面\工具 v1.0.4")
    windows_exe = reuse.venv_python(windows_root)
    assert windows_exe.parts[-3:] == (".venv", "Scripts", "python.exe")
    monkeypatch.setattr(reuse.sys, "platform", "linux")
    linux_exe = reuse.venv_python(Path("/tmp/proj"))
    assert linux_exe.parts[-3:] == (".venv", "bin", "python")

    target = tmp_path / "python.exe"
    target.write_bytes(b"")

    def fake_run(cmd, **kwargs):
        assert Path(cmd[0]) == target
        assert cmd[1:] == ["-c", "import sys; print('%d.%d' % sys.version_info[:2])"]

        class Result:
            returncode = 0
            stdout = "3.11\n"
            stderr = ""

        return Result()

    monkeypatch.setattr(reuse.subprocess, "run", fake_run)
    assert probe_version(target) == (3, 11)


def test_reuse_this_interpreter_and_reject_314_without_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import tools.venv_reuse as reuse

    subprocess.run([sys.executable, "-m", "venv", str(tmp_path / ".venv")], check=True)
    exe = venv_python(tmp_path)
    assert exe.is_file()
    assert not exe.is_symlink() or sys.platform != "win32"
    assert probe_version(exe) == sys.version_info[:2]
    assert main([str(tmp_path)]) == 10
    assert exe.is_file()

    other = tmp_path / "other"
    bad = venv_python(other)
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not-a-python")
    monkeypatch.setattr(reuse, "probe_version", lambda path: (3, 14))
    assert main([str(other)]) == 12
    assert bad.is_file()
    assert bad.read_bytes() == b"not-a-python"


def test_bat_call_survives_trailing_slash_spaces_and_chinese():
    bat = (ROOT / "启动本地工具.bat").read_text(encoding="ascii")
    for line in bat.splitlines():
        if line.lower().lstrip().startswith("for ") and "%~dp0" in line:
            raise AssertionError(line)
    assert 'cd /d "%~dp0."' in bat
    assert '"%PYEXE%" tools\\launch_install.py' in bat
    python_exe = r"C:\Users\86138\AppData\Local\Programs\Python\Python311\python.exe"
    project = "C:\\Users\\86138\\数模 工具\\math-modeling-algorithm-selector-v1.0.4\\"
    old = f'"{python_exe}" "{project}tools\\venv_reuse.py" "{project}"'
    old_argv, old_open = cmd_argv(old)
    assert old_open is True
    assert any('"' in part for part in old_argv)
    new = f'"{python_exe}" tools\\launch_install.py'
    new_argv, new_open = cmd_argv(new)
    assert new_open is False
    assert new_argv == [python_exe, r"tools\launch_install.py"]
    dotted = f'cd /d "{project}."'
    dotted_argv, dotted_open = cmd_argv(dotted)
    assert dotted_open is False
    assert dotted_argv[-1].endswith("\\.")


def test_launch_dry_run_reads_official_index_choice():
    env = os.environ.copy()
    env.pop("PYTHONUTF8", None)
    env["PYTHONUTF8"] = "0"
    env.pop("PYTHONIOENCODING", None)
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "launch_install.py"), "--dry-run"],
        input="P\n",
        capture_output=True,
        cwd=ROOT,
        check=False,
        env=env,
        encoding="utf-8",
        errors="strict",
    )
    assert completed.returncode == 0, completed.stderr
    output = completed.stdout
    assert "venv_action=" in output
    assert "https://pypi.org/simple" in output
    assert "--timeout 60" in output and "--retries 5" in output
    assert "requirements.txt" in output
    assert "pip config set" not in output
    assert "dry_run=1" in output
    assert not (ROOT / ".venv").exists()


def test_launcher_sets_utf8_and_does_not_edit_pip_config():
    bat = (ROOT / "启动本地工具.bat").read_text(encoding="ascii")
    shell = (ROOT / "启动本地工具.sh").read_text(encoding="utf-8")
    launcher = (ROOT / "tools" / "launch_install.py").read_text(encoding="utf-8")
    for text in (bat, shell, launcher):
        assert "PYTHONUTF8" in text
        assert "rmdir" not in text.lower()
        assert "Remove-Item" not in text
        assert "pip config set" not in text
    assert "https://pypi.org/simple" in launcher
    assert "launch_install.py" in bat
    assert "launch_install.py" in shell
    assert "py -3 -m" not in bat
    assert "python -m venv" not in bat
    assert "python -m pip" not in bat
    assert 'set "RC=%ERRORLEVEL%"' in bat
    assert "exit /b %RC%" in bat
    launcher_source = (ROOT / "tools" / "launch_install.py").read_text(encoding="utf-8")
    assert "os.execv(" not in launcher_source
    assert "execv(" not in launcher_source


def test_unicode_space_venv_serves_and_failure_is_not_zero(tmp_path: Path):
    from tools.launch_install import run_argv, serve_command

    root = tmp_path / "数模 工具" / "math-modeling-algorithm-selector-v1.0.4"
    subprocess.run([sys.executable, "-m", "venv", str(root / ".venv")], check=True)
    exe = venv_python(root)
    assert " " in str(exe)
    assert exe.is_file()
    failed = run_argv([str(exe), "-c", "import sys; raise SystemExit(4)"])
    assert failed == 4
    missing = run_argv([str(root / "没有 这个解释器.exe"), "-c", "print(1)"])
    assert missing == 1
    unreachable = run_argv(serve_command(exe))
    assert unreachable != 0

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    script = root / "serve_once.py"
    ready = root / "ready.txt"
    script.write_text(
        "import os, sys\n"
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        data = b'SERVED:' + sys.executable.encode('utf-8')\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Length', str(len(data)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(data)\n"
        "    def log_message(self, *args):\n"
        "        return\n"
        "server = ThreadingHTTPServer(('127.0.0.1', int(os.environ['PORT'])), H)\n"
        "open(os.environ['READY'], 'w', encoding='utf-8').write('up')\n"
        "server.handle_request()\n",
        encoding="utf-8",
    )
    holder: dict[str, int] = {}

    def serve_once():
        holder["code"] = run_argv(
            [str(exe), str(script)],
            env={
                **os.environ,
                "PORT": str(port),
                "READY": str(ready),
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
            },
        )

    thread = threading.Thread(target=serve_once, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not ready.is_file():
        if time.time() > deadline or (holder.get("code") not in (None,) and not thread.is_alive()):
            raise AssertionError(f"server did not listen, exit={holder.get('code')}")
        time.sleep(0.05)
    time.sleep(0.2)
    with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
        client.sendall(b"GET / HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
        payload = b""
        while True:
            chunk = client.recv(4096)
            if not chunk:
                break
            payload += chunk
    body = payload.split(b"\r\n\r\n", 1)[-1]
    thread.join(timeout=20)
    assert holder["code"] == 0
    assert b"SERVED:" in body, payload[:400]
    reported = body.split(b"SERVED:", 1)[1].decode("utf-8")
    assert Path(reported).resolve() == exe.resolve()
