"""requirements 必须能被 GBK 的 pip 读入；已有合格 .venv 只复用。"""

from pathlib import Path

import pytest

from tools.venv_reuse import classify, main, probe_version

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENT_FILES = ("requirements.txt", "requirements.lock.txt", "requirements-dev.txt")


def test_requirements_have_no_bom_and_open_as_gbk():
    for name in REQUIREMENT_FILES:
        raw = (ROOT / name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        raw.decode("ascii")
        with (ROOT / name).open("r", encoding="gbk") as handle:
            text = handle.read()
        assert "numpy" in text or name == "requirements-dev.txt"
        assert "\xae" not in text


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


def test_probe_reuses_fake_311_and_stops_314(tmp_path: Path):
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    exe = venv_bin / "python"
    exe.write_text("#!/bin/sh\necho 3.11\n", encoding="ascii")
    exe.chmod(0o755)
    assert probe_version(exe) == (3, 11)
    assert main([str(tmp_path)]) == 10
    exe.write_text("#!/bin/sh\necho 3.14\n", encoding="ascii")
    assert main([str(tmp_path)]) == 12
    assert exe.is_file()


def test_launcher_sets_utf8_reuses_venv_and_offers_pypi():
    bat = (ROOT / "启动本地工具.bat").read_text(encoding="ascii")
    shell = (ROOT / "启动本地工具.sh").read_text(encoding="utf-8")
    for text in (bat, shell):
        assert "PYTHONUTF8=1" in text
        assert "venv_reuse.py" in text
        assert "https://pypi.org/simple" in text
        assert "--timeout 60" in text
        assert "--retries 5" in text
        assert "pip.ini" in text
        assert "pip config set" not in text
        assert "rmdir" not in text.lower()
        assert "Remove-Item" not in text
    assert "call :pick_py 3.12" in bat
    assert "py -3 -m" not in bat
    assert "python -m venv" not in bat
    assert "python -m pip" not in bat
    assert r".venv\Scripts\python.exe" in bat
    assert "PYTHONIOENCODING=utf-8" in shell
