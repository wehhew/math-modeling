"""把画像和比较写成可读的 Markdown / HTML。用户内容全部转义。"""

from __future__ import annotations

import html
import json

import pandas as pd

from mmsel.roles import STRONG_SENSITIVE, suggest_roles


def profile_markdown(profile: dict) -> str:
    lines = [
        "# 数据画像",
        "",
        f"- 状态：{profile.get('status')}",
        f"- 画像编号：{profile.get('profile_id')}",
        "- 相关不是因果。离群只标记不删除。缺失机制未根据缺失图案断言。",
        "- 敏感列的原值不在本摘要中展开。",
        "",
        "## 规模",
        "",
        _ev(profile["scale_and_sampling"]["n_rows"], "行数"),
        _ev(profile["scale_and_sampling"]["n_columns"], "列数"),
        _ev(profile["scale_and_sampling"]["sampling_strategy"], "抽样"),
        "",
        "## 列",
        "",
    ]
    for column in profile["columns"]:
        lines.append(
            f"- {column['column_name']}：语义 {column['semantic_type']}，标识符 {column['is_identifier_code']}，敏感 {column['sensitive']}。{column.get('notes') or ''}"
        )
    lines.extend(["", "## 缺失与重复", "", _ev(profile["quality"]["missing_patterns"]["rates"], "缺失率")])
    lines.append(profile["quality"]["missing_patterns"]["mechanism_assertion"]["notes"])
    lines.append(_ev(profile["quality"]["duplicates"], "重复行"))
    lines.append(_ev(profile["quality"]["outliers"]["flags"], "离群标记"))
    lines.append("离群政策：" + profile["quality"]["outliers"]["policy"])
    lines.extend(["", "## 时间与分组", "", _ev(profile["temporal"]["frequency"], "时间"), _ev(profile["temporal"]["seasonality"], "季节")])
    lines.append(_ev(profile["grouping_and_leakage"]["repeated_measures"], "重复测量"))
    lines.append("")
    lines.append(profile.get("notes") or "")
    return "\n".join(lines)


def profile_html(profile: dict) -> str:
    body = html.escape(profile_markdown(profile))
    return (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><title>数据画像</title>"
        "<style>body{font-family:'Microsoft YaHei',sans-serif;margin:32px;line-height:1.6;background:#f4f1ea;color:#1c2430}"
        "pre{white-space:pre-wrap}</style></head><body><pre>"
        + body
        + "</pre></body></html>"
    )


def report_markdown(result: dict) -> str:
    lines = ["# 选型报告", "", result.get("explanation") or "", "", "## 偏好", ""]
    prefs = (result.get("run") or {}).get("preference_cards") or {}
    for key, label in (("performance", "性能优先"), ("speed", "速度优先"), ("interpretability", "可解释性优先")):
        card = prefs.get(key)
        lines.append(f"- {label}：{json.dumps(card, ensure_ascii=False) if card else '无'}")
    lines.append("")
    lines.append("帕累托：" + "、".join((result.get("run") or {}).get("pareto") or []) )
    lines.append("")
    lines.append("绝对最优：否。人审：未完成。")
    return "\n".join(lines)


def report_html(result: dict) -> str:
    return (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><title>选型报告</title>"
        "<style>body{font-family:'Microsoft YaHei',sans-serif;margin:32px;background:#f4f1ea;color:#1c2430}"
        "pre{white-space:pre-wrap}</style></head><body><pre>"
        + html.escape(report_markdown(result))
        + "</pre></body></html>"
    )


def masked_preview(frame: pd.DataFrame, roles: dict | None, show_raw: bool, rows: int = 5) -> list[dict]:
    roles = roles or {}
    suggestions = suggest_roles(frame)
    view = frame.head(rows).copy()
    records = []
    for _, series in view.iterrows():
        item = {}
        for name, value in series.items():
            role = roles.get(str(name), "unassigned")
            hide = (not show_raw) and (
                role in {"sensitive", "identifier"}
                or suggestions.get(str(name)) in {"sensitive", "identifier"}
                or bool(STRONG_SENSITIVE.search(str(name)))
            )
            if hide:
                item[str(name)] = "已遮蔽"
            elif pd.isna(value):
                item[str(name)] = None
            else:
                item[str(name)] = value if isinstance(value, (int, float, str, bool)) else str(value)
        records.append(item)
    return records


def _ev(item: dict, label: str) -> str:
    status = item.get("status")
    scope = item.get("scope")
    value = item.get("value")
    summary = (item.get("evidence") or {}).get("summary", "")
    return f"- {label}：status={status}，scope={scope}，值={value}。证据：{summary}"
