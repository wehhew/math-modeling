"""评价：显式方向和权重。没有标签就不能用准确率挑选方法。"""

from __future__ import annotations

import numpy as np

from mmsel.errors import UserFacingError
from mmsel.models import CHAPTER_OF, DISPLAY_NAME, INTERPRETABILITY, estimator_note, interpretability_source

RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def run_evaluation(payload: dict) -> dict:
    alternatives = list(payload.get("alternatives") or [])
    criteria = list(payload.get("criteria") or [])
    matrix = np.asarray(payload.get("matrix"), dtype=float)
    if len(alternatives) < 2:
        raise UserFacingError("至少需要两个备选方案。")
    if len(criteria) < 1:
        raise UserFacingError("至少需要一个指标，并写明效益型或成本型。")
    if matrix.shape != (len(alternatives), len(criteria)):
        raise UserFacingError("矩阵行数必须等于方案数，列数必须等于指标数。")
    if not np.isfinite(matrix).all():
        raise UserFacingError("评价指标含有缺失或非数值。工具不会替你填指标。")
    directions = []
    weights = []
    names = []
    for item in criteria:
        direction = item.get("direction")
        if direction not in {"benefit", "cost"}:
            raise UserFacingError(f"指标「{item.get('name')}」必须显式填写 benefit 或 cost。")
        if "weight" not in item:
            raise UserFacingError(f"指标「{item.get('name')}」缺少显式权重。工具不会自动配权。")
        weight = float(item["weight"])
        if weight < 0:
            raise UserFacingError("权重不能为负。")
        directions.append(direction)
        weights.append(weight)
        names.append(str(item.get("name")))
    raw_weights = np.asarray(weights, dtype=float)
    if raw_weights.sum() <= 0:
        raise UserFacingError("权重之和必须为正。")
    constant_names = []
    keep_idx = []
    for idx, name in enumerate(names):
        column = matrix[:, idx]
        if float(np.max(column)) == float(np.min(column)):
            constant_names.append(name)
        else:
            keep_idx.append(idx)
    if not keep_idx:
        raise UserFacingError("所有指标都是常数或全零，没有区分度，已停止。")
    matrix = matrix[:, keep_idx]
    directions = [directions[idx] for idx in keep_idx]
    names = [names[idx] for idx in keep_idx]
    raw_weights = raw_weights[keep_idx]
    weights_used = raw_weights / raw_weights.sum()
    renormalized = bool(abs(raw_weights.sum() - 1) > 1e-6)
    topsis = _topsis(matrix, directions, weights_used)
    weighted = _weighted_sum(matrix, directions, weights_used)
    equal = np.full(len(criteria), 1 / len(criteria))
    equal_topsis = _topsis(matrix, directions, equal)
    sensitivity = _sensitivity(matrix, directions, weights_used, float(payload.get("weight_perturbation", 0.1)))
    candidates = [
        _score_candidate("topsis", topsis, "按你给出的方向和归一化权重计算贴近度。"),
        _score_candidate("weighted_sum", weighted, "先按方向做极差缩放，再乘显式权重。尺度与 TOPSIS 的向量归一不同。"),
    ]
    preferences = {
        "user_weight_topsis": _order(alternatives, topsis),
        "equal_weight_topsis": _order(alternatives, equal_topsis),
        "weighted_sum": _order(alternatives, weighted),
    }
    ahp = None
    fuzzy = None
    if payload.get("ahp"):
        ahp = ahp_weights(payload["ahp"])
        candidates.append(_method_candidate("ahp", "ran" if ahp["consistent"] else "failed", ahp["summary"], ahp["consistent"]))
    else:
        candidates.append(_method_candidate("ahp", "not_run", "未提供成对判断矩阵，不从指标表反推 AHP。", False))
    if payload.get("fuzzy"):
        fuzzy = fuzzy_eval(payload["fuzzy"])
        candidates.append(_method_candidate("fuzzy", "ran", "按你提供的隶属度和权重合成。隶属度不是概率。", True))
    else:
        candidates.append(_method_candidate("fuzzy", "not_run", "未提供隶属度，不自动做模糊评价。", False))
    return {
        "task": "evaluation",
        "alternatives": alternatives,
        "criteria": names,
        "directions": directions,
        "weights_input": raw_weights.tolist(),
        "weights_used": weights_used.tolist(),
        "weights_renormalized": renormalized,
        "excluded_constant_criteria": constant_names,
        "scale_note": "TOPSIS 用列向量范数；加权和用按方向的极差缩放。两者分数不能混成一个准确率。",
        "preferences": preferences,
        "sensitivity": sensitivity,
        "ahp": ahp,
        "fuzzy": fuzzy,
        "candidates": candidates,
        "accuracy_not_used": True,
        "statement": "没有方案的真实标签，不能用预测精度声称 TOPSIS 比加权和更正确。不同权重和尺度会改变名次。",
        "ranking_uses_test": False,
        "warnings": [
            "评价结果是给定方向、权重和尺度下的相对次序，不是绝对最优。",
            *(["常数或全零指标已排除，不参与排序：" + "、".join(constant_names)] if constant_names else []),
            "成本型是数值越小越接近理想；效益型相反。负值也按这个方向处理，不会先取绝对值。",
        ],
        "protocol": {"name": "not_applicable", "rank": False, "reason": "评价没有监督标签，不做交叉验证准确率。", "std_available": False},
        "split": {"mode": "not_applicable"},
        "seed": payload.get("seed"),
        "n_rows": len(alternatives),
        "n_train": None,
        "n_test": 0,
        "target": None,
        "features": names,
        "test_check_count": 0,
        "test_checked_ids": [],
    }


def _topsis(matrix: np.ndarray, directions: list[str], weights: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(norms == 0):
        raise UserFacingError("有指标全为 0，无法做向量归一。")
    weighted = matrix / norms * weights
    best = []
    worst = []
    for idx, direction in enumerate(directions):
        column = weighted[:, idx]
        if direction == "benefit":
            best.append(column.max())
            worst.append(column.min())
        else:
            best.append(column.min())
            worst.append(column.max())
    best = np.asarray(best)
    worst = np.asarray(worst)
    d_best = np.linalg.norm(weighted - best, axis=1)
    d_worst = np.linalg.norm(weighted - worst, axis=1)
    denom = d_best + d_worst
    if np.any(denom == 0):
        raise UserFacingError("理想解距离为零，无法计算贴近度。")
    return d_worst / denom


def _weighted_sum(matrix: np.ndarray, directions: list[str], weights: np.ndarray) -> np.ndarray:
    scaled = np.zeros_like(matrix, dtype=float)
    for idx, direction in enumerate(directions):
        column = matrix[:, idx]
        span = float(column.max() - column.min())
        if span == 0:
            scaled[:, idx] = 0.5
            continue
        if direction == "benefit":
            scaled[:, idx] = (column - column.min()) / span
        else:
            scaled[:, idx] = (column.max() - column) / span
    return scaled @ weights


def _order(names: list[str], scores: np.ndarray) -> list[dict]:
    order = np.argsort(-scores, kind="mergesort")
    return [{"alternative": names[i], "score": float(scores[i]), "rank": rank + 1} for rank, i in enumerate(order)]


def _sensitivity(matrix, directions, weights, delta: float) -> dict:
    base = _order([str(i) for i in range(len(matrix))], _topsis(matrix, directions, weights))
    base_top = base[0]["alternative"]
    changes = []
    for idx in range(len(weights)):
        for factor in (1 + delta, max(0.01, 1 - delta)):
            trial = weights.copy()
            trial[idx] = trial[idx] * factor
            trial = trial / trial.sum()
            top = _order([str(i) for i in range(len(matrix))], _topsis(matrix, directions, trial))[0]["alternative"]
            changes.append({"criterion": int(idx), "factor": factor, "top_changed": top != base_top})
    return {
        "perturbation": delta,
        "n_trials": len(changes),
        "n_top_changed": int(sum(item["top_changed"] for item in changes)),
        "note": "权重按比例扰动后重新归一。名次变化说明结果依赖权重，不是数据里的精度冠军。",
    }


def ahp_weights(payload: dict) -> dict:
    names = list(payload.get("criteria") or [])
    matrix = np.asarray(payload.get("pairwise"), dtype=float)
    n = len(names)
    if n < 2 or n > 10 or matrix.shape != (n, n):
        raise UserFacingError("AHP 判断矩阵需要 2 到 10 阶，且为方阵。")
    if np.any(matrix <= 0) or not np.isfinite(matrix).all():
        raise UserFacingError("判断矩阵必须是正数。")
    eigvals, eigvecs = np.linalg.eig(matrix)
    idx = int(np.argmax(eigvals.real))
    lam = float(eigvals[idx].real)
    weights = np.abs(eigvecs[:, idx].real)
    weights = weights / weights.sum()
    ci = (lam - n) / (n - 1) if n > 1 else 0.0
    ri = RI.get(n)
    cr = None if not ri else ci / ri
    consistent = bool(ri == 0 or (cr is not None and cr < 0.1))
    summary = (
        f"最大特征值约 {lam:.4f}，CI={ci:.4f}，CR={None if cr is None else round(cr, 4)}。"
        + ("一致性可接受，权重可以参与后续加权。" if consistent else "CR 不低于 0.1，判断不一致，本次不把这组权重用于排名。")
    )
    return {
        "criteria": names,
        "weights": weights.tolist(),
        "lambda_max": lam,
        "ci": ci,
        "ri": ri,
        "cr": cr,
        "consistent": consistent,
        "weights_applied": consistent,
        "summary": summary,
    }


def fuzzy_eval(payload: dict) -> dict:
    alternatives = list(payload.get("alternatives") or [])
    grades = list(payload.get("grades") or [])
    weights = np.asarray(payload.get("weights"), dtype=float)
    membership = np.asarray(payload.get("membership"), dtype=float)
    if membership.ndim != 3:
        raise UserFacingError("模糊评价的隶属度应为 方案 × 因素 × 评语。")
    if membership.shape[0] != len(alternatives) or membership.shape[2] != len(grades):
        raise UserFacingError("隶属度维度与方案或评语不一致。")
    if weights.shape != (membership.shape[1],):
        raise UserFacingError("模糊评价的因素权重长度必须等于因素数。")
    if abs(weights.sum() - 1) > 1e-6:
        weights = weights / weights.sum()
    grade_score = np.linspace(1, 0, len(grades))
    rows = []
    for idx, name in enumerate(alternatives):
        composed = weights @ membership[idx]
        composed = composed / composed.sum() if composed.sum() else composed
        rows.append({"alternative": name, "membership": composed.tolist(), "score": float(composed @ grade_score)})
    return {
        "grades": grades,
        "results": rows,
        "note": "评语分数从高到低均匀赋值，只用于展示合成结果。隶属度不是概率，分数也不是分类准确率。",
    }


def _score_candidate(model_id: str, scores: np.ndarray, note: str) -> dict:
    shell = _method_candidate(model_id, "ran", note, True)
    shell["primary_metric_name"] = "within_method_score"
    shell["primary_metric_mean"] = None
    shell["direction"] = "not_a_shared_accuracy"
    shell["rank_eligible"] = False
    shell["notes"] = note + " 不同方法的分数尺度不同，不合成一个准确率，也不互排名次冠军。"
    shell["score_preview"] = [float(v) for v in scores]
    return shell


def _method_candidate(model_id, status, notes, ok: bool) -> dict:
    return {
        "id": model_id,
        "display_name": DISPLAY_NAME[model_id],
        "chapter_id": CHAPTER_OF[model_id],
        "status": status,
        "origin": "本次实跑" if status == "ran" else ("实跑失败" if status == "failed" else "理论未实跑"),
        "rank_eligible": False,
        "primary_metric_name": None,
        "primary_metric_mean": None,
        "primary_metric_std": None,
        "std_is_confidence_interval": False,
        "direction": None,
        "runtime_sec": 0.0,
        "interpretability": INTERPRETABILITY[model_id],
        "interpretability_source": interpretability_source(model_id),
        "premises": [estimator_note(model_id)],
        "risks": [notes, "无真实标签，不能用精度挑选评价方法。"],
        "notes": notes,
        "test_metric": None,
        "test_used_for_ranking": False,
        "params": {},
        "ok": ok,
    }
