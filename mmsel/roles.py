"""字段角色只作建议，必须由用户选定后才进入模型。"""

from __future__ import annotations

import re

import pandas as pd

from mmsel.errors import UserFacingError

STRONG_SENSITIVE = re.compile(r"(身份证|护照|手机|电话|phone|mobile|email|邮箱|住址|银行卡)", re.I)
ID_HINT = re.compile(r"(^id$|_id$|编号|代码|code|uuid|学号|工号|卡号)", re.I)
TIME_HINT = re.compile(r"(时间|日期|date|time|timestamp)", re.I)
ROLES = {"target", "feature", "identifier", "time", "group", "ignore", "sensitive", "unassigned"}


def suggest_column(name: str, series: pd.Series) -> str | None:
    text = str(name)
    n = len(series)
    nunique = int(series.nunique(dropna=True))
    if STRONG_SENSITIVE.search(text):
        return "sensitive"
    if ID_HINT.search(text) or (n >= 8 and nunique == n and pd.api.types.is_integer_dtype(series)):
        return "identifier"
    if TIME_HINT.search(text):
        parsed = pd.to_datetime(series, errors="coerce")
        if parsed.notna().mean() >= 0.8:
            return "time"
    return None


def suggest_roles(frame: pd.DataFrame) -> dict[str, str]:
    suggestions = {}
    for name in frame.columns:
        hint = suggest_column(name, frame[name])
        if hint:
            suggestions[str(name)] = hint
    return suggestions


def normalize_roles(frame: pd.DataFrame, roles: dict | None) -> dict[str, str]:
    incoming = roles or {}
    normalized = {}
    for name in frame.columns:
        role = incoming.get(name, incoming.get(str(name), "unassigned"))
        if role not in ROLES:
            raise UserFacingError(f"列「{name}」的角色无效。")
        normalized[str(name)] = role
    return normalized


def assert_single_role_targets(roles: dict[str, str], task: str) -> None:
    targets = [name for name, role in roles.items() if role == "target"]
    times = [name for name, role in roles.items() if role == "time"]
    groups = [name for name, role in roles.items() if role == "group"]
    if task in {"regression", "classification", "time_series"} and len(targets) != 1:
        raise UserFacingError("预测、分类或时序任务必须且只能指定一个目标列。")
    if task == "time_series" and len(times) != 1:
        raise UserFacingError("时序任务必须指定一个时间列。工具不会把行号当成时间。")
    if len(times) > 1:
        raise UserFacingError("一次只接受一个时间列。")
    if len(groups) > 1:
        raise UserFacingError("一次只接受一个分组列。")
    if len(targets) > 1:
        raise UserFacingError("一次只接受一个目标列。")
