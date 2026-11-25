"""记录实际导入的包版本，便于复现。"""

from __future__ import annotations

import importlib.metadata as metadata
import platform
import sys


def package_versions() -> dict[str, str]:
    names = ["numpy", "pandas", "scipy", "scikit-learn", "openpyxl", "Flask", "jsonschema"]
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = "未安装"
    return found


def runtime_note() -> str:
    return f"Python {sys.version.split()[0]}；{platform.system()} {platform.release()}。运行时间随机器变化，不能拿去和别的环境比绝对值。"
