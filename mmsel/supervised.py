"""回归与分类：训练折内拟合预处理，训练内验证排序，测试只查一次。"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error

from mmsel.errors import UserFacingError, public_fail_text
from mmsel.limits import (
    DEFAULT_BUDGET_SEC,
    DEFAULT_CV_FOLDS,
    DEFAULT_SEED,
    DEFAULT_TEST_RATIO,
    HIGH_CARDINALITY_UNIQUE,
    MAX_BUDGET_SEC,
    MIN_ROWS_FOR_HOLDOUT,
    MIN_TRAIN_FOR_RANK,
    MLP_MAX_FEATURES,
    MLP_MAX_ROWS,
)
from mmsel.models import make_pipeline
from mmsel.splits import assert_split_allowed, group_holdout, group_overlap, iter_splits, make_cv_splitter, random_holdout, time_holdout

REGRESSION_MODELS = ["dummy_mean", "linear", "ridge", "tree_reg", "forest_reg"]
CLASSIFICATION_MODELS = ["dummy_clf", "logistic", "linear_svm", "tree_clf", "forest_clf"]


def prepare_supervised_frame(frame: pd.DataFrame, roles: dict[str, str], task: str, allow_identifier_features: bool = False) -> dict:
    work = frame.reset_index(drop=True).copy()
    target = _one(roles, "target")
    time_column = _one(roles, "time")
    group_column = _one(roles, "group")
    features = [name for name, role in roles.items() if role == "feature"]
    if target in features:
        raise UserFacingError("目标列不能同时作为特征。")
    if time_column and time_column in features:
        raise UserFacingError("时间列不能默认作为预测特征。它只用于切分顺序。")
    if group_column and group_column in features:
        raise UserFacingError("分组列不能同时作为特征，否则组编号会泄漏进模型。")
    blocked = []
    for name in list(features):
        if roles.get(name) == "identifier" or _looks_blocked_id(name):
            if not allow_identifier_features:
                blocked.append(name)
                features.remove(name)
    y = work[target]
    missing = int(y.isna().sum())
    keep = y.notna()
    work = work.loc[keep].reset_index(drop=True)
    y = work[target]
    if len(work) == 0:
        raise UserFacingError("目标全部缺失，没有可训练的标签。")
    if y.nunique(dropna=True) <= 1:
        raise UserFacingError("目标列是常数，无法比较模型。")
    if task == "regression" and not pd.api.types.is_numeric_dtype(y):
        coerced = pd.to_numeric(y, errors="coerce")
        if coerced.notna().mean() < 0.9:
            raise UserFacingError("回归目标不是数值。若它是类别，请改用分类任务。")
        y = coerced
        work[target] = y
        work = work.loc[y.notna()].reset_index(drop=True)
        y = work[target]
    if task == "classification":
        y = y.astype(str)
        work[target] = y
    warnings = []
    if missing:
        warnings.append(f"已剔除目标缺失的 {missing} 行，没有把缺失标签填成假标签。")
    if blocked:
        warnings.append("这些列像标识符或被禁止，未进入特征：" + "、".join(blocked))
    if not features:
        raise UserFacingError("确认后的特征里没有可用列。常数列、标识符和高基数列会在切分之后只根据训练集排除。")
    kept = list(features)
    kind = "numeric" if task == "regression" else ("binary" if y.nunique() == 2 else "multiclass")
    return {
        "frame": work,
        "y": y,
        "features": kept,
        "target": target,
        "time_column": time_column,
        "group_column": group_column,
        "warnings": warnings,
        "target_kind": kind,
        "dropped_missing_target": missing,
    }


def _looks_blocked_id(name: str) -> bool:
    from mmsel.roles import STRONG_SENSITIVE

    return bool(STRONG_SENSITIVE.search(str(name)))


def _features_from_train_only(train_frame: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    """常数和高基数只看训练集。测试段的取值不参与删列。"""
    warnings = []
    kept = []
    n_train = len(train_frame)
    for name in features:
        series = train_frame[name]
        if series.nunique(dropna=True) <= 1:
            warnings.append(f"训练集里「{name}」是常数，已排除。这个判断没有看测试段。")
            continue
        if not pd.api.types.is_numeric_dtype(series):
            nunique = int(series.nunique(dropna=True))
            if nunique > HIGH_CARDINALITY_UNIQUE or nunique > max(30, int(0.5 * n_train)):
                warnings.append(f"训练集里类别列「{name}」基数过高（{nunique}），已排除。没有用测试段的新类别来决定。")
                continue
        kept.append(name)
    if not kept:
        raise UserFacingError("按训练集筛完后没有可用特征。没有为了留下特征去看测试段。")
    return kept, warnings


def _one(roles: dict, role: str) -> str | None:
    found = [name for name, value in roles.items() if value == role]
    return found[0] if found else None


def run_supervised(frame: pd.DataFrame, roles: dict[str, str], task: str, spec: dict) -> dict:
    if task not in {"regression", "classification"}:
        raise UserFacingError("内部任务类型错误。")
    prepared = prepare_supervised_frame(
        frame,
        roles,
        task,
        allow_identifier_features=bool(spec.get("allow_identifier_features", False)),
    )
    work = prepared["frame"]
    y = prepared["y"]
    features = prepared["features"]
    split_mode = spec.get("split_mode") or ("group" if prepared["group_column"] else "random")
    if prepared["time_column"] and not spec.get("split_mode"):
        split_mode = "time"
    assert_split_allowed(task, split_mode, prepared["time_column"], prepared["group_column"])
    seed = int(spec.get("seed", DEFAULT_SEED))
    budget = min(float(spec.get("budget_sec", DEFAULT_BUDGET_SEC)), MAX_BUDGET_SEC)
    test_ratio = float(spec.get("test_ratio", DEFAULT_TEST_RATIO))
    if len(work) < MIN_ROWS_FOR_HOLDOUT:
        return _degraded(prepared, task, "行数不足以同时保留最终测试和训练内验证。已停止，不产出伪 CV 排名。", spec)
    train_idx, test_idx, split_info = _holdout(work, y, prepared, split_mode, test_ratio, seed, task)
    if prepared["group_column"] and split_mode == "time":
        overlap = group_overlap(work[prepared["group_column"]], train_idx, test_idx)
        split_info["group_overlap_count"] = len(overlap)
        if overlap:
            raise UserFacingError(
                f"时间切分后有 {len(overlap)} 个分组同时出现在训练和测试。"
                "不能勾选确认来忽略分组。请去掉分组，或改成没有时间列的分组任务。"
            )
    if prepared["time_column"] and split_mode == "group":
        raise UserFacingError(
            "已经有时间列时，不能改成按组打乱。那会把较晚的目标放进训练。本版本不提供确认按钮来跳过这一泄漏。"
        )
    features, feature_warnings = _features_from_train_only(work.iloc[train_idx], features)
    prepared["warnings"].extend(feature_warnings)
    prepared["features"] = features
    X = work[features]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = None if not prepared["group_column"] else work.iloc[train_idx][prepared["group_column"]].astype(str)
    protocol = _protocol(task, y_train, groups_train, int(spec.get("cv_folds", DEFAULT_CV_FOLDS)), split_mode)
    model_ids = _model_ids(task, spec, len(work), X_train.shape[1])
    started = time.perf_counter()
    candidates = []
    for model_id in model_ids:
        if time.perf_counter() - started > budget:
            candidates.append(_skipped(model_id, "累计时间已超过预算，该候选没有开始。未运行不是已验证。"))
            continue
        candidates.append(
            _evaluate_model(
                model_id,
                task,
                X_train,
                y_train,
                groups_train,
                protocol,
                seed,
                budget,
            )
        )
    frozen = _freeze_ids(candidates)
    test_used = []
    if protocol["rank"] and frozen:
        for model_id in frozen:
            _attach_test_once(candidates, model_id, task, X_train, y_train, X_test, y_test, seed)
            test_used.append(model_id)
    return {
        "task": task,
        "prepared": {k: v for k, v in prepared.items() if k not in {"frame", "y"}},
        "warnings": prepared["warnings"],
        "split": split_info,
        "protocol": protocol,
        "candidates": candidates,
        "ranking_uses_test": False,
        "test_checked_ids": test_used,
        "test_check_count": 1 if test_used else 0,
        "seed": seed,
        "budget_sec": budget,
        "features": features,
        "n_rows": int(len(work)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "target": prepared["target"],
        "target_kind": prepared["target_kind"],
    }


def _holdout(work, y, prepared, split_mode, test_ratio, seed, task):
    if split_mode == "time":
        return time_holdout(work[prepared["time_column"]], test_ratio)
    if split_mode == "group":
        return group_holdout(work[prepared["group_column"]], test_ratio, seed)
    return random_holdout(work.index, y, test_ratio, seed, stratify=task == "classification")


def _protocol(task: str, y_train: pd.Series, groups_train, folds: int, split_mode: str) -> dict:
    n_train = int(len(y_train))
    if n_train < MIN_TRAIN_FOR_RANK:
        return {"name": "insufficient_no_fake_cv", "rank": False, "folds": 0, "reason": "训练行太少，不能做诚实验证。", "std_available": False}
    if task == "classification":
        counts = y_train.astype(str).value_counts()
        if int(counts.min()) < 2:
            return {
                "name": "insufficient_no_fake_cv",
                "rank": False,
                "folds": 0,
                "reason": "训练集里至少有一个类别少于 2 个样本，无法分层验证。不产出伪 CV。",
                "std_available": False,
            }
        use_folds = min(int(folds), int(counts.min()))
        if use_folds < 2:
            return {"name": "insufficient_no_fake_cv", "rank": False, "folds": 0, "reason": "少数类不足以支持两折。", "std_available": False}
        if split_mode == "group" and groups_train is not None:
            n_groups = int(groups_train.nunique())
            use_folds = min(use_folds, n_groups)
            if use_folds < 2:
                return {"name": "insufficient_no_fake_cv", "rank": False, "folds": 0, "reason": "训练组数量不足以做分组验证。", "std_available": False}
            return {"name": "group_kfold", "rank": True, "folds": use_folds, "reason": "只在训练组内做分组折，测试组不参与。", "std_available": True}
        reason = "训练内分层交叉验证。"
        if use_folds < folds:
            reason += f" 少数类只有 {int(counts.min())} 个，折数降为 {use_folds}。"
        return {"name": "stratified_cv", "rank": True, "folds": use_folds, "reason": reason, "std_available": True}
    if split_mode == "group" and groups_train is not None:
        use_folds = min(int(folds), int(groups_train.nunique()))
        if use_folds < 2:
            return {"name": "insufficient_no_fake_cv", "rank": False, "folds": 0, "reason": "训练组太少。", "std_available": False}
        return {"name": "group_kfold", "rank": True, "folds": use_folds, "reason": "训练内分组折。", "std_available": True}
    if n_train < 24:
        return {
            "name": "single_internal_validation",
            "rank": True,
            "folds": 1,
            "reason": "训练样本不足以做交叉验证。只做一次训练内留出，不称 CV，也不报告标准差。",
            "std_available": False,
        }
    use_folds = min(int(folds), max(2, n_train // 8))
    return {"name": "kfold", "rank": True, "folds": use_folds, "reason": "训练内 K 折。测试段不进入这些折。", "std_available": True}


def _model_ids(task: str, spec: dict, n_rows: int, n_features: int) -> list[str]:
    if spec.get("models"):
        wanted = list(spec["models"])
    else:
        wanted = list(REGRESSION_MODELS if task == "regression" else CLASSIFICATION_MODELS)
        if spec.get("enable_mlp"):
            wanted.append("mlp_reg" if task == "regression" else "mlp_clf")
        if task == "regression" and spec.get("enable_svr"):
            wanted.append("svr")
    allowed = set(REGRESSION_MODELS + ["svr", "mlp_reg"] if task == "regression" else CLASSIFICATION_MODELS + ["mlp_clf"])
    unknown = [item for item in wanted if item not in allowed]
    if unknown:
        raise UserFacingError("请求了当前任务没有的模型：" + "、".join(unknown))
    result = []
    for model_id in wanted:
        if model_id in {"mlp_reg", "mlp_clf"} and (n_rows > MLP_MAX_ROWS or n_features > MLP_MAX_FEATURES or not spec.get("enable_mlp")):
            continue
        result.append(model_id)
    if any(model_id in {"mlp_reg", "mlp_clf"} for model_id in wanted) and not any(
        model_id in {"mlp_reg", "mlp_clf"} for model_id in result
    ):
        result.append("mlp_blocked")
    return result


def _skipped(model_id: str, reason: str) -> dict:
    if model_id == "mlp_blocked":
        model_id = "mlp_reg"
        reason = "多层感知机超出本次行数、特征数或预算开关，未运行。"
    return _candidate_shell(model_id, "not_run", reason, rank_eligible=False)


def _candidate_shell(model_id: str, status: str, notes: str, rank_eligible: bool) -> dict:
    from mmsel.models import CHAPTER_OF, DISPLAY_NAME, INTERPRETABILITY, estimator_note, interpretability_source

    if model_id not in DISPLAY_NAME:
        model_id = "mlp_reg"
    return {
        "id": model_id,
        "display_name": DISPLAY_NAME[model_id],
        "chapter_id": CHAPTER_OF[model_id],
        "status": status,
        "origin": "本次实跑" if status == "ran" else ("实跑失败" if status == "failed" else "未运行"),
        "rank_eligible": rank_eligible,
        "primary_metric_name": None,
        "primary_metric_mean": None,
        "primary_metric_std": None,
        "std_is_confidence_interval": False,
        "direction": None,
        "runtime_sec": None,
        "interpretability": INTERPRETABILITY[model_id],
        "interpretability_source": interpretability_source(model_id),
        "premises": [estimator_note(model_id)],
        "risks": [notes] if notes else [],
        "notes": notes,
        "test_metric": None,
        "test_used_for_ranking": False,
        "params": {},
    }


def _evaluate_model(model_id, task, X_train, y_train, groups_train, protocol, seed, budget) -> dict:
    if model_id == "mlp_blocked":
        return _skipped(model_id, "")
    metric_name = "MAE" if task == "regression" else "balanced_accuracy"
    direction = "lower_better" if task == "regression" else "higher_better"
    shell = _candidate_shell(model_id, "ran", "", rank_eligible=False)
    shell["primary_metric_name"] = metric_name
    shell["direction"] = direction
    shell["params"] = {"seed": seed, "pipeline": "imputer+scaler/onehot 只在训练折拟合", "handle_unknown": "ignore", "n_jobs": 1, "per_candidate_hard_timeout_sec": float(budget)}
    if not protocol["rank"]:
        shell["status"] = "not_run"
        shell["origin"] = "未运行"
        shell["notes"] = protocol["reason"]
        shell["risks"] = [protocol["reason"] + " 未运行不是已验证。"]
        return shell
    from mmsel.budget import run_bounded

    kind, payload = run_bounded(
        _cv_scores,
        float(budget),
        args=(model_id, task, X_train, y_train, groups_train, protocol, seed),
    )
    if kind == "timeout":
        shell["status"] = "not_run"
        shell["origin"] = "未运行"
        shell["notes"] = "单个候选超过硬时间上限，进程已终止。没有采用未完成的拟合，也不是已验证结果。"
        shell["risks"] = [shell["notes"]]
        shell["rank_eligible"] = False
        shell["params"]["per_candidate_hard_timeout_sec"] = float(budget)
        shell["params"]["n_jobs"] = 1
        return shell
    if kind != "ok":
        shell["status"] = "failed"
        shell["origin"] = "实跑失败"
        shell["notes"] = str(payload)
        shell["risks"] = [shell["notes"]]
        shell["rank_eligible"] = False
        return shell
    scores, elapsed = payload
    if not scores:
        shell["status"] = "failed"
        shell["origin"] = "实跑失败"
        shell["notes"] = "验证折没有可用分数。"
        shell["risks"] = [shell["notes"]]
        return shell
    shell["primary_metric_mean"] = float(np.mean(scores))
    shell["primary_metric_std"] = float(np.std(scores, ddof=1)) if protocol["std_available"] and len(scores) > 1 else None
    shell["runtime_sec"] = float(elapsed)
    shell["rank_eligible"] = True
    shell["notes"] = protocol["reason"] + " 折间标准差不是置信区间。"
    if task == "classification":
        shell["risks"] = ["排序用平衡准确率。另存的准确率只作对照，类别不均衡时它会偏向多数类。"]
    else:
        shell["risks"] = ["排序用 MAE。R² 不是本次排序指标。"]
    shell["validation_scores"] = [float(s) for s in scores]
    return shell


def _cv_scores(model_id, task, X_train, y_train, groups_train, protocol, seed):
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    if groups_train is not None:
        groups_train = groups_train.reset_index(drop=True)
    if protocol["name"] == "single_internal_validation":
        cut = max(1, int(len(X_train) * 0.25))
        folds = [(np.arange(0, len(X_train) - cut), np.arange(len(X_train) - cut, len(X_train)))]
    else:
        splitter = make_cv_splitter(protocol["name"], protocol["folds"], seed)
        folds = list(iter_splits(splitter, X_train, y_train, groups_train, protocol["name"]))
    scores = []
    started = time.perf_counter()
    for train_pos, valid_pos in folds:
        if len(valid_pos) == 0 or len(train_pos) == 0:
            continue
        y_valid = y_train.iloc[valid_pos]
        if task == "classification" and int(y_valid.nunique()) < 2:
            continue
        try:
            model = make_pipeline(X_train, model_id, seed)
            model.fit(X_train.iloc[train_pos], y_train.iloc[train_pos])
            pred = model.predict(X_train.iloc[valid_pos])
            scores.append(_metric(task, y_valid, pred))
        except Exception as exc:  # noqa: BLE001
            raise UserFacingError(public_fail_text(exc)) from exc
    return scores, time.perf_counter() - started


def _metric(task, y_true, pred) -> float:
    if task == "regression":
        return float(mean_absolute_error(y_true, pred))
    return float(balanced_accuracy_score(y_true, pred))


def _freeze_ids(candidates: list[dict]) -> list[str]:
    from mmsel.recommend import pick_preferences

    prefs = pick_preferences(candidates)
    ids = []
    for key in ("performance", "speed", "interpretability"):
        chosen = prefs.get(key)
        if chosen and chosen["id"] not in ids:
            ids.append(chosen["id"])
    return ids


def _attach_test_once(candidates, model_id, task, X_train, y_train, X_test, y_test, seed) -> None:
    model = make_pipeline(X_train, model_id, seed)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    value = _metric(task, y_test, pred)
    for candidate in candidates:
        if candidate["id"] == model_id:
            candidate["test_metric"] = float(value)
            candidate["test_used_for_ranking"] = False
            candidate["risks"] = list(candidate.get("risks") or []) + ["最终测试只检查已冻结的偏好候选，不据此重排。"]


def _degraded(prepared, task, reason, spec) -> dict:
    return {
        "task": task,
        "prepared": {k: v for k, v in prepared.items() if k not in {"frame", "y"}},
        "warnings": prepared["warnings"] + [reason],
        "split": {"mode": "not_split", "reason": reason},
        "protocol": {"name": "insufficient_no_fake_cv", "rank": False, "folds": 0, "reason": reason, "std_available": False},
        "candidates": [_skipped(model_id, reason) for model_id in (REGRESSION_MODELS if task == "regression" else CLASSIFICATION_MODELS)],
        "ranking_uses_test": False,
        "test_checked_ids": [],
        "test_check_count": 0,
        "seed": int(spec.get("seed", DEFAULT_SEED)),
        "budget_sec": float(spec.get("budget_sec", DEFAULT_BUDGET_SEC)),
        "features": prepared["features"],
        "n_rows": int(len(prepared["frame"])),
        "n_train": 0,
        "n_test": 0,
        "target": prepared["target"],
        "target_kind": prepared["target_kind"],
    }


def fit_preprocessor_statistics(frame: pd.DataFrame, features: list[str], seed: int = DEFAULT_SEED):
    """供泄漏测试：返回只在给定行上拟合的流水线。"""
    model = make_pipeline(frame[features], "ridge", seed)
    return model
