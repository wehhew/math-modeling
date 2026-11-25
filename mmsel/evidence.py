"""画像条目：未知必须显式标出，并写清全量还是抽样。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def dumps_strict(value: Any, indent: int | None = 2) -> str:
    """只输出严格 JSON。NaN 和 Infinity 先变成 null，不允许默认的非标准字面量。"""
    import json

    return json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False, indent=indent)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is pd.NaT:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _evidence(summary: str, method: str, n_used: int, n_total, limitations: str) -> dict:
    return {
        "summary": summary,
        "method": method,
        "n_used": int(n_used),
        "n_total_if_sampled": None if n_total is None else int(n_total),
        "limitations": limitations or "",
    }


def known(value, scope: str, summary: str, method: str, n_used: int, n_total=None, limitations: str = "", uncertainty: str = "") -> dict:
    item = {
        "status": "known",
        "scope": scope,
        "value": json_safe(value),
        "evidence": _evidence(summary, method, n_used, n_total, limitations),
    }
    if uncertainty:
        item["uncertainty"] = uncertainty
    return item


def unknown(summary: str, scope: str = "not_computed", method: str = "not_computed") -> dict:
    return {
        "status": "unknown",
        "scope": scope,
        "value": None,
        "evidence": _evidence(summary, method, 0, None, summary),
    }


def not_applicable(summary: str) -> dict:
    return {
        "status": "not_applicable",
        "scope": "not_computed",
        "value": None,
        "evidence": _evidence(summary, "not_applicable", 0, None, ""),
    }


def insufficient(summary: str, n_used: int, scope: str = "full", n_total=None) -> dict:
    return {
        "status": "insufficient_sample",
        "scope": scope,
        "value": None,
        "evidence": _evidence(summary, "insufficient_sample", n_used, n_total, summary),
    }
