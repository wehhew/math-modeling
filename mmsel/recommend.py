"""多维参考：性能、速度、可解释性与帕累托。不混合成一个准确率，不称绝对最优。"""

from __future__ import annotations


def oriented_performance(candidate: dict) -> float | None:
    value = candidate.get("primary_metric_mean")
    if value is None:
        return None
    if candidate.get("direction") == "lower_better":
        return -float(value)
    if candidate.get("direction") == "higher_better":
        return float(value)
    return None


def rankable(candidates: list[dict]) -> list[dict]:
    return [
        item
        for item in candidates
        if item.get("rank_eligible") and item.get("status") == "ran" and oriented_performance(item) is not None and item.get("runtime_sec") is not None
    ]


def pareto_front(candidates: list[dict]) -> list[str]:
    pool = rankable(candidates)
    keep = []
    for item in pool:
        dominated = False
        for other in pool:
            if other["id"] == item["id"]:
                continue
            if _dominates(other, item):
                dominated = True
                break
        if not dominated:
            keep.append(item["id"])
    return keep


def _dominates(left: dict, right: dict) -> bool:
    better_or_equal = (
        oriented_performance(left) >= oriented_performance(right)
        and float(left["runtime_sec"]) <= float(right["runtime_sec"])
        and int(left["interpretability"]) >= int(right["interpretability"])
    )
    strict = (
        oriented_performance(left) > oriented_performance(right)
        or float(left["runtime_sec"]) < float(right["runtime_sec"])
        or int(left["interpretability"]) > int(right["interpretability"])
    )
    return better_or_equal and strict


def pick_preferences(candidates: list[dict]) -> dict:
    pool = rankable(candidates)
    if not pool:
        return {"performance": None, "speed": None, "interpretability": None}

    def perf_key(item):
        return (oriented_performance(item), -float(item["runtime_sec"]), int(item["interpretability"]), item["id"])

    performance = max(pool, key=perf_key)
    speed = min(pool, key=lambda item: (float(item["runtime_sec"]), -oriented_performance(item), item["id"]))
    interpretability = max(
        pool,
        key=lambda item: (int(item["interpretability"]), oriented_performance(item), -float(item["runtime_sec"]), item["id"]),
    )
    return {"performance": performance, "speed": speed, "interpretability": interpretability}


def optional_weighted(candidates: list[dict], weights: dict | None) -> dict | None:
    if not weights:
        return None
    pool = rankable(candidates)
    if len(pool) < 1:
        return None
    raw = {
        "performance": float(weights.get("performance", 0)),
        "speed": float(weights.get("speed", 0)),
        "interpretability": float(weights.get("interpretability", 0)),
    }
    if any(value < 0 for value in raw.values()) or sum(raw.values()) <= 0:
        return {"error": "可选权重必须非负且和为正。未使用加权总分。"}
    total = sum(raw.values())
    used = {key: value / total for key, value in raw.items()}
    perf_values = [oriented_performance(item) for item in pool]
    time_values = [float(item["runtime_sec"]) for item in pool]
    interp_values = [float(item["interpretability"]) for item in pool]
    rows = []
    for item in pool:
        perf_scale = _minmax(perf_values, oriented_performance(item))
        speed_scale = _minmax([-value for value in time_values], -float(item["runtime_sec"]))
        interp_scale = _minmax(interp_values, float(item["interpretability"]))
        score = used["performance"] * perf_scale + used["speed"] * speed_scale + used["interpretability"] * interp_scale
        rows.append(
            {
                "id": item["id"],
                "display_name": item["display_name"],
                "weighted_score": score,
                "scales": {"performance": perf_scale, "speed": speed_scale, "interpretability": interp_scale},
            }
        )
    rows.sort(key=lambda row: (-row["weighted_score"], row["id"]))
    return {
        "weights_input": raw,
        "weights_used": used,
        "scale": "在本次已实跑且可排序的候选内部做极差缩放。换一批模型或换一台机器，时间和分数都会变。",
        "runtime_is_environment_dependent": True,
        "not_accuracy": True,
        "ranking": rows,
        "note": "这是可选加权参考，不是准确率，也不是绝对最优。",
    }


def _minmax(values: list[float], value: float) -> float:
    lo, hi = min(values), max(values)
    if hi == lo:
        return 0.5
    return (value - lo) / (hi - lo)


def preference_summary(chosen: dict | None) -> dict | None:
    if not chosen:
        return None
    std = chosen.get("primary_metric_std")
    return {
        "id": chosen["id"],
        "display_name": chosen["display_name"],
        "chapter_id": chosen["chapter_id"],
        "metric": chosen.get("primary_metric_name"),
        "mean": chosen.get("primary_metric_mean"),
        "std": std,
        "std_note": "交叉验证或滚动验证的折间标准差，不是置信区间。" if std is not None else "本次没有标准差。不要把它空白处填成置信区间。",
        "runtime_sec": chosen.get("runtime_sec"),
        "interpretability": chosen.get("interpretability"),
        "test_metric_not_for_ranking": chosen.get("test_metric"),
    }
