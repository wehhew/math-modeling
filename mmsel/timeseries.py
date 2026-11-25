"""时序：朴素/季节条件基线与滞后回归。不用随机 CV，不用未来目标。"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from mmsel.errors import UserFacingError
from mmsel.limits import DEFAULT_BUDGET_SEC, DEFAULT_SEED, DEFAULT_TEST_RATIO, MAX_BUDGET_SEC, TIME_LAGS, TREE_MAX_DEPTH
from mmsel.models import CHAPTER_OF, DISPLAY_NAME, INTERPRETABILITY, estimator_note, interpretability_source
from mmsel.splits import assert_split_allowed


def make_lag_matrix(y: np.ndarray, lag: int, exog: np.ndarray | None = None, exog_known_now: bool = False) -> dict:
    """第 t 行只使用 y[t-lag:t]，不包含 y[t] 及更晚的目标。"""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if lag < 1:
        raise UserFacingError("滞后阶数至少为 1。")
    if n <= lag + 2:
        raise UserFacingError("序列太短，无法构造滞后特征并留下测试段。")
    rows = []
    targets = []
    indices = []
    feature_ends = []
    for t in range(lag, n):
        window = y[t - lag : t]
        if np.isnan(window).any() or np.isnan(y[t]):
            continue
        features = list(window)
        if exog is not None:
            past = exog[t - lag : t]
            if np.isnan(past).any():
                continue
            features.extend(list(np.ravel(past)))
            if exog_known_now:
                if np.isnan(exog[t]).any():
                    continue
                features.extend(list(np.ravel(exog[t])))
        rows.append(features)
        targets.append(y[t])
        indices.append(t)
        feature_ends.append(t - 1)
    if len(rows) < 8:
        raise UserFacingError("去掉缺失后，可用的滞后样本太少。")
    return {
        "X": np.asarray(rows, dtype=float),
        "y": np.asarray(targets, dtype=float),
        "t": np.asarray(indices, dtype=int),
        "feature_end": np.asarray(feature_ends, dtype=int),
        "lag": lag,
    }


def run_timeseries(frame: pd.DataFrame, roles: dict[str, str], spec: dict) -> dict:
    assert_split_allowed("time_series", spec.get("split_mode") or "time", _one(roles, "time"), _one(roles, "group"))
    if spec.get("split_mode") not in {None, "time"}:
        raise UserFacingError("时序任务的切分只能是 time。")
    work = frame.reset_index(drop=True).copy()
    target = _one(roles, "target")
    time_column = _one(roles, "time")
    group_column = _one(roles, "group")
    if target is None or time_column is None:
        raise UserFacingError("时序任务需要目标列和时间列。")
    y_raw = pd.to_numeric(work[target], errors="coerce")
    times = pd.to_datetime(work[time_column], errors="coerce")
    if times.isna().any():
        raise UserFacingError("时间列有缺失或无法解析，不能做时序比较。")
    order = np.argsort(times.to_numpy(), kind="mergesort")
    y = y_raw.to_numpy()[order]
    times_sorted = times.to_numpy()[order]
    groups = None if group_column is None else work[group_column].astype(str).to_numpy()[order]
    lag = int(spec.get("lags", TIME_LAGS))
    period = spec.get("seasonal_period")
    period = None if period in {None, "", 0} else int(period)
    packed = make_lag_matrix(y, lag)
    if np.any(packed["feature_end"] >= packed["t"]):
        raise UserFacingError("滞后构造使用了当期或未来目标，已停止。")
    n = len(packed["y"])
    n_test = max(1, int(round(n * float(spec.get("test_ratio", DEFAULT_TEST_RATIO)))))
    n_test = min(n_test, max(1, n // 3))
    cut = n - n_test
    if cut < lag + 3:
        raise UserFacingError("滞后之后的训练段太短。")
    train_slice = slice(0, cut)
    test_slice = slice(cut, n)
    train_t = packed["t"][train_slice]
    test_t = packed["t"][test_slice]
    if times_sorted[train_t].max() > times_sorted[test_t].min():
        raise UserFacingError("时序训练段晚于测试段，已停止。")
    warnings = [
        "一步预测只用过去的实际目标做滞后，不用未来目标。",
        "周期只有在你填写 seasonal_period 时才用于季节基线，画像不会据此宣称真实季节。",
    ]
    acknowledge = bool(spec.get("acknowledge_conflict", False))
    if groups is not None:
        overlap = sorted(set(groups[train_t]) & set(groups[test_t]))
        if overlap and not acknowledge:
            raise UserFacingError(
                f"时间切分后有 {len(overlap)} 个分组同时出现在训练时段和测试时段。"
                "组隔离与预测未来不能同时成立。请去掉分组，或显式确认接受这种泄漏风险。"
            )
        if overlap:
            warnings.append("已确认时间切分优先。同一分组跨过切分点，不能把结果解释成组间隔离。")
    seed = int(spec.get("seed", DEFAULT_SEED))
    budget = min(float(spec.get("budget_sec", DEFAULT_BUDGET_SEC)), MAX_BUDGET_SEC)
    X_train = packed["X"][train_slice]
    y_train = packed["y"][train_slice]
    X_test = packed["X"][test_slice]
    y_test = packed["y"][test_slice]
    origins = _origins(len(y_train), lag)
    protocol = _protocol(len(origins))
    planned = ["naive", "seasonal_naive", "lag_ridge", "lag_tree"]
    if spec.get("enable_mlp"):
        planned.append("mlp_forecast")
    candidates = []
    started = time.perf_counter()
    context = {
        "y_full": y,
        "packed": packed,
        "train_slice": train_slice,
        "test_slice": test_slice,
        "period": period,
        "origins": origins,
        "seed": seed,
        "protocol": protocol,
    }
    for model_id in planned:
        if time.perf_counter() - started > budget:
            candidates.append(_shell(model_id, "not_run", "已达到时间预算，未运行。", False))
            continue
        candidates.append(_run_one(model_id, context))
    from mmsel.recommend import pick_preferences

    prefs = pick_preferences(candidates)
    frozen = []
    for key in ("performance", "speed", "interpretability"):
        chosen = prefs.get(key)
        if chosen and chosen["id"] not in frozen:
            frozen.append(chosen["id"])
    if protocol["rank"]:
        for model_id in frozen:
            value = _test_metric(model_id, context)
            for candidate in candidates:
                if candidate["id"] == model_id and candidate["status"] == "ran":
                    candidate["test_metric"] = value
                    candidate["test_used_for_ranking"] = False
    return {
        "task": "time_series",
        "warnings": warnings,
        "split": {
            "mode": "time",
            "n_train": int(cut),
            "n_test": int(n - cut),
            "time_overlap": 0,
        },
        "protocol": protocol,
        "candidates": candidates,
        "ranking_uses_test": False,
        "test_checked_ids": frozen if protocol["rank"] else [],
        "test_check_count": 1 if protocol["rank"] and frozen else 0,
        "seed": seed,
        "budget_sec": budget,
        "features": [f"lag_{i}" for i in range(1, lag + 1)],
        "n_rows": int(len(work)),
        "n_train": int(cut),
        "n_test": int(n - cut),
        "target": target,
        "target_kind": "numeric",
        "prepared": {"dropped_missing_target": int(y_raw.isna().sum()), "warnings": warnings},
        "lag_audit": {
            "max_feature_time_minus_target_time": int(np.max(packed["feature_end"] - packed["t"])),
            "uses_future_target": bool(np.any(packed["feature_end"] >= packed["t"])),
        },
    }


def _one(roles, role):
    found = [name for name, value in roles.items() if value == role]
    return found[0] if found else None


def _origins(n_train: int, lag: int) -> list[int]:
    start = max(lag + 2, int(n_train * 0.5))
    points = list(range(start, n_train - 1))
    if len(points) > 8:
        idx = np.linspace(0, len(points) - 1, 8).astype(int)
        points = [points[i] for i in idx]
    return points


def _protocol(n_origins: int) -> dict:
    if n_origins >= 3:
        return {
            "name": "rolling_origin",
            "rank": True,
            "folds": n_origins,
            "reason": "训练时段内的滚动起点验证。不是随机 K 折。",
            "std_available": True,
        }
    if n_origins == 1:
        return {
            "name": "single_internal_validation",
            "rank": True,
            "folds": 1,
            "reason": "训练时段只够一次滚动检查，不称交叉验证，不报告标准差。",
            "std_available": False,
        }
    return {
        "name": "insufficient_no_fake_cv",
        "rank": False,
        "folds": 0,
        "reason": "训练时段太短，无法做滚动验证，也不用全样本回代冒充。",
        "std_available": False,
    }


def _shell(model_id, status, notes, rank_eligible) -> dict:
    return {
        "id": model_id,
        "display_name": DISPLAY_NAME[model_id],
        "chapter_id": CHAPTER_OF[model_id],
        "status": status,
        "origin": "本次实跑" if status == "ran" else ("实跑失败" if status == "failed" else "未运行"),
        "rank_eligible": rank_eligible,
        "primary_metric_name": "MAE",
        "primary_metric_mean": None,
        "primary_metric_std": None,
        "std_is_confidence_interval": False,
        "direction": "lower_better",
        "runtime_sec": None,
        "interpretability": INTERPRETABILITY[model_id],
        "interpretability_source": interpretability_source(model_id),
        "premises": [estimator_note(model_id), "禁止使用未来实际目标。"],
        "risks": [notes] if notes else [],
        "notes": notes,
        "test_metric": None,
        "test_used_for_ranking": False,
        "params": {},
    }


def _run_one(model_id: str, context: dict) -> dict:
    protocol = context["protocol"]
    if model_id == "seasonal_naive":
        period = context["period"]
        if not period or period < 2:
            return _shell(model_id, "not_run", "未提供不小于 2 的季节周期。不从曲线声称季节，因此不运行季节基线。", False)
        if len(context["y_full"]) < period * 2:
            return _shell(model_id, "not_run", "序列短于两个给定周期，季节基线样本不足。", False)
    if model_id == "mlp_forecast":
        return _shell(model_id, "not_run", "时序神经网络默认不跑。打开 enable_mlp 且样本足够时才会尝试，本版本仍把它标为预算可选项。", False) if not context.get("run_mlp") else _shell(model_id, "not_run", "本版本不把神经网络预测放进默认可执行榜。", False)
    if not protocol["rank"]:
        return _shell(model_id, "not_run", protocol["reason"], False)
    started = time.perf_counter()
    scores = []
    for origin in context["origins"]:
        pred = _predict_origin(model_id, context, origin)
        actual = context["packed"]["y"][origin]
        scores.append(abs(float(pred) - float(actual)))
    shell = _shell(model_id, "ran", protocol["reason"] + " 折间标准差不是置信区间。", True)
    shell["primary_metric_mean"] = float(np.mean(scores))
    shell["primary_metric_std"] = float(np.std(scores, ddof=1)) if protocol["std_available"] and len(scores) > 1 else None
    shell["runtime_sec"] = float(time.perf_counter() - started)
    shell["validation_scores"] = scores
    shell["params"] = {"seed": context["seed"], "lag": int(context["packed"]["lag"]), "period": context["period"]}
    return shell


def _predict_origin(model_id: str, context: dict, origin: int) -> float:
    packed = context["packed"]
    y = packed["y"]
    X = packed["X"]
    if model_id == "naive":
        return float(y[origin - 1])
    if model_id == "seasonal_naive":
        period = int(context["period"])
        return float(y[origin - period])
    train_end = origin
    if train_end < 4:
        return float(y[origin - 1])
    pipe = _lag_model(model_id, context["seed"])
    pipe.fit(X[:train_end], y[:train_end])
    return float(pipe.predict(X[origin : origin + 1])[0])


def _lag_model(model_id: str, seed: int) -> Pipeline:
    if model_id == "lag_tree":
        model = DecisionTreeRegressor(max_depth=TREE_MAX_DEPTH, min_samples_leaf=2, random_state=seed)
    else:
        model = Ridge(alpha=1.0)
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def _test_metric(model_id: str, context: dict):
    packed = context["packed"]
    cut = context["train_slice"].stop
    errors = []
    for pos in range(cut, len(packed["y"])):
        if model_id == "naive":
            pred = float(packed["y"][pos - 1])
        elif model_id == "seasonal_naive":
            period = context["period"]
            if not period or pos - int(period) < 0:
                return None
            pred = float(packed["y"][pos - int(period)])
        else:
            pipe = _lag_model(model_id, context["seed"])
            pipe.fit(packed["X"][:cut], packed["y"][:cut])
            pred = float(pipe.predict(packed["X"][pos : pos + 1])[0])
        errors.append(abs(pred - float(packed["y"][pos])))
    if not errors:
        return None
    return float(np.mean(errors))


def refit_scaler_mean(y: np.ndarray, lag: int = TIME_LAGS) -> float:
    packed = make_lag_matrix(y, lag)
    pipe = _lag_model("lag_ridge", DEFAULT_SEED)
    cut = max(lag + 2, int(len(packed["y"]) * 0.8))
    pipe.fit(packed["X"][:cut], packed["y"][:cut])
    return float(pipe.named_steps["scaler"].mean_[0])
