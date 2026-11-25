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
    if group_column is not None:
        raise UserFacingError(
            "本版本不做面板或多实体时序。分组列不能靠“确认”忽略：同一实体会同时出现在训练和测试里。"
            "请先筛成一个实体并去掉分组列；工具不会自动把多实体拆开建模。"
        )
    y_raw = pd.to_numeric(work[target], errors="coerce")
    times = pd.to_datetime(work[time_column], errors="coerce")
    if times.isna().any() or y_raw.isna().any():
        raise UserFacingError("时间或目标有缺失。本版本不先填补再做滞后，因为填补会碰到以后的值。")
    order = np.argsort(times.to_numpy(), kind="mergesort")
    y = y_raw.to_numpy()[order]
    times_sorted = pd.Series(times.to_numpy()[order])
    if times_sorted.duplicated().any():
        raise UserFacingError("存在重复时间戳。不能把同一时刻的多行排成滞后，已拒绝。")
    deltas = times_sorted.diff().dropna()
    if len(deltas) == 0 or deltas.min() <= pd.Timedelta(0) or deltas.nunique() != 1:
        raise UserFacingError("时间间隔不规则或不是严格递增。本版本不插值、不声称季节，也不把不等间隔当成等距滞后。")
    lag = int(spec.get("lags", TIME_LAGS))
    period = spec.get("seasonal_period")
    period = None if period in {None, "", 0} else int(period)
    n = len(y)
    if n < lag + 8:
        raise UserFacingError("序列太短，无法先留出测试段再构造滞后。")
    n_test = max(1, int(round(n * float(spec.get("test_ratio", DEFAULT_TEST_RATIO)))))
    n_test = min(n_test, max(1, n // 3))
    cut = n - n_test
    if cut <= lag + 3:
        raise UserFacingError("按时间留出测试段之后，训练段不够构造滞后。")
    # 先固定原始时间切分，再用训练段自己的过去构造滞后。训练矩阵不读取测试目标。
    train_pack = make_lag_matrix(y[:cut], lag)
    if np.any(train_pack["feature_end"] >= train_pack["t"]) or np.any(train_pack["t"] >= cut):
        raise UserFacingError("训练滞后碰到了当期、未来或测试段，已停止。")
    warnings = [
        "先按时间留下测试段，再只用训练段里的过去目标构造滞后。",
        "一步测试可以用更早的实际值，但拟合和排序都不看测试段。",
        "周期只有在你填写 seasonal_period 时才用于季节基线，画像不会据此宣称真实季节。",
        "每个候选有单独的硬时间上限；超时的候选被终止，不是已验证结果。",
    ]
    seed = int(spec.get("seed", DEFAULT_SEED))
    budget = min(float(spec.get("budget_sec", DEFAULT_BUDGET_SEC)), MAX_BUDGET_SEC)
    origins = _origins(len(train_pack["y"]), lag)
    protocol = _protocol(len(origins))
    planned = ["naive", "seasonal_naive", "lag_ridge", "lag_tree"]
    if spec.get("enable_mlp"):
        planned.append("mlp_forecast")
    candidates = []
    context = {
        "y_raw": y,
        "cut": cut,
        "train_pack": train_pack,
        "period": period,
        "origins": origins,
        "seed": seed,
        "protocol": protocol,
        "budget_sec": budget,
        "lag": lag,
    }
    for model_id in planned:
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
            "raw_cut": int(cut),
            "train_feature_max_index": int(np.max(train_pack["feature_end"])),
            "train_target_max_index": int(np.max(train_pack["t"])),
            "uses_future_target": bool(np.any(train_pack["feature_end"] >= train_pack["t"])),
            "train_sees_test_index": bool(np.any(train_pack["t"] >= cut) or np.any(train_pack["feature_end"] >= cut)),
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


def _score_origins(model_id: str, context: dict) -> list[float]:
    packed = context["train_pack"]
    scores = []
    for origin in context["origins"]:
        pred = _predict_from_train_pack(model_id, context, origin)
        scores.append(abs(float(pred) - float(packed["y"][origin])))
    return scores


def _run_one(model_id: str, context: dict) -> dict:
    from mmsel.budget import run_bounded

    protocol = context["protocol"]
    if model_id == "seasonal_naive":
        period = context["period"]
        train_len = int(context["cut"])
        if not period or period < 2:
            return _shell(model_id, "not_run", "未提供不小于 2 的季节周期。不从曲线声称季节，因此不运行季节基线。", False)
        if train_len < period * 2:
            return _shell(model_id, "not_run", "训练段短于两个给定周期。不用测试段凑周期，季节基线不运行。", False)
    if model_id == "mlp_forecast":
        return _shell(
            model_id,
            "not_run",
            "时序神经网络本版本不实跑，只保留讲义。未运行不是已验证。",
            False,
        )
    if not protocol["rank"]:
        return _shell(model_id, "not_run", protocol["reason"], False)
    started = time.perf_counter()
    kind, payload = run_bounded(_score_origins, float(context["budget_sec"]), args=(model_id, context))
    if kind == "timeout":
        return _shell(model_id, "not_run", "单个候选超过硬时间上限，进程已终止。这不是已验证结果。", False)
    if kind != "ok":
        return _shell(model_id, "failed", str(payload), False)
    scores = payload
    shell = _shell(model_id, "ran", protocol["reason"] + " 折间标准差不是置信区间。", True)
    shell["primary_metric_mean"] = float(np.mean(scores))
    shell["primary_metric_std"] = float(np.std(scores, ddof=1)) if protocol["std_available"] and len(scores) > 1 else None
    shell["runtime_sec"] = float(time.perf_counter() - started)
    shell["validation_scores"] = scores
    shell["params"] = {"seed": context["seed"], "lag": int(context["lag"]), "period": context["period"], "per_candidate_hard_timeout_sec": context["budget_sec"], "n_jobs": 1}
    return shell


def _predict_from_train_pack(model_id: str, context: dict, origin: int) -> float:
    packed = context["train_pack"]
    y = packed["y"]
    if model_id == "naive":
        return float(y[origin - 1])
    if model_id == "seasonal_naive":
        return float(y[origin - int(context["period"])])
    if origin < 4:
        return float(y[origin - 1])
    pipe = _lag_model(model_id, context["seed"])
    pipe.fit(packed["X"][:origin], y[:origin])
    return float(pipe.predict(packed["X"][origin : origin + 1])[0])


def _lag_model(model_id: str, seed: int) -> Pipeline:
    if model_id == "lag_tree":
        model = DecisionTreeRegressor(max_depth=TREE_MAX_DEPTH, min_samples_leaf=2, random_state=seed)
    else:
        model = Ridge(alpha=1.0)
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def _test_metric(model_id: str, context: dict):
    """最终检查只用已经在训练段拟合的模型。一步特征只取 t 之前的实际值。"""
    y = context["y_raw"]
    cut = int(context["cut"])
    lag = int(context["lag"])
    train_pack = context["train_pack"]
    errors = []
    pipe = None
    if model_id in {"lag_ridge", "lag_tree"}:
        pipe = _lag_model(model_id, context["seed"])
        pipe.fit(train_pack["X"], train_pack["y"])
    for t in range(cut, len(y)):
        if t < lag:
            continue
        if model_id == "naive":
            pred = float(y[t - 1])
        elif model_id == "seasonal_naive":
            period = context["period"]
            if not period or t - int(period) < 0:
                return None
            pred = float(y[t - int(period)])
        else:
            window = y[t - lag : t].reshape(1, -1)
            pred = float(pipe.predict(window)[0])
        errors.append(abs(pred - float(y[t])))
    if not errors:
        return None
    return float(np.mean(errors))


def refit_scaler_mean(y: np.ndarray, lag: int = TIME_LAGS) -> float:
    n_test = max(1, int(round(len(y) * 0.2)))
    cut = len(y) - n_test
    packed = make_lag_matrix(y[:cut], lag)
    pipe = _lag_model("lag_ridge", DEFAULT_SEED)
    pipe.fit(packed["X"], packed["y"])
    return float(pipe.named_steps["scaler"].mean_[0])
