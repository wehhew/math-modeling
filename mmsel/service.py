"""CLI 和 Web 共用的分析流程。"""

from __future__ import annotations

import pandas as pd

from mmsel.cluster import run_clustering
from mmsel.errors import UserFacingError
from mmsel.evaluation import run_evaluation
from mmsel.explain import explain_run
from mmsel.optimize import run_optimization
from mmsel.profile_build import build_profile
from mmsel.recommend import optional_weighted, pareto_front, pick_preferences, preference_summary
from mmsel.records import build_input_contract, build_selection_record, table_hash, validate
from mmsel.roles import assert_single_role_targets, normalize_roles, suggest_roles
from mmsel.screening import STRUCTURE_NEEDS, screen
from mmsel.supervised import run_supervised
from mmsel.timeseries import run_timeseries

TASKS = {
    "regression",
    "classification",
    "time_series",
    "clustering",
    "evaluation",
    "optimization",
    "graph",
    "mechanism_simulation",
}


def profile_only(frame: pd.DataFrame, roles: dict | None, file_meta: dict, **kwargs) -> dict:
    roles = normalize_roles(frame, roles)
    profile = build_profile(frame, roles=roles, **_profile_kwargs(file_meta, kwargs))
    validate("profile.schema.json", profile)
    return {
        "profile": profile,
        "suggestions": suggest_roles(frame),
        "roles": roles,
    }


def analyze(frame: pd.DataFrame, roles: dict | None, task: str, spec: dict | None = None, file_meta: dict | None = None) -> dict:
    if task not in TASKS:
        raise UserFacingError("未知任务类型。")
    spec = dict(spec or {})
    file_meta = dict(file_meta or {"file_id": "file1", "given_name": "table", "format": "csv"})
    roles = normalize_roles(frame, roles)
    if not spec.get("features_confirmed", False) and task in {"regression", "classification", "time_series", "clustering"}:
        raise UserFacingError("请先确认字段角色。建议不会自动变成模型特征。")
    assert_single_role_targets(roles, task)
    spec["task"] = task
    spec["target"] = _role_name(roles, "target")
    spec["time_column"] = _role_name(roles, "time")
    spec["group_column"] = _role_name(roles, "group")
    spec["sensitive_columns"] = [name for name, role in roles.items() if role in {"sensitive", "identifier"}]
    spec.setdefault("target_kind", _target_kind(frame, spec.get("target"), task))
    profile = build_profile(frame, roles=roles, **_profile_kwargs(file_meta, {"units": spec.get("units"), "granularity": spec.get("granularity"), "sheet_name": file_meta.get("sheet"), "other_sheets": file_meta.get("other_sheets"), "join_report": file_meta.get("join_report"), "contract_ref": spec.get("contract_id")}))
    validate("profile.schema.json", profile)
    context = _context(task, spec, frame, roles)
    screening = screen(task, context)
    if task in {"regression", "classification"}:
        run = run_supervised(frame, roles, task, spec)
    elif task == "time_series":
        run = run_timeseries(frame, roles, spec)
    elif task == "clustering":
        run = run_clustering(frame, roles, spec)
        run["n_rows"] = int(len(frame))
    elif task in {"graph", "mechanism_simulation"}:
        run = _structure_run(task)
    else:
        raise UserFacingError("评价和优化请使用各自的结构化输入，不要把普通表直接当成决策模型或评价矩阵。")
    return _finish(frame, roles, spec, file_meta, profile, screening, run)


def analyze_evaluation(payload: dict, file_meta: dict | None = None) -> dict:
    file_meta = file_meta or {"file_id": "eval1", "given_name": "evaluation.json", "format": "json"}
    run = run_evaluation(payload)
    spec = {
        "task": "evaluation",
        "question": payload.get("question") or "综合评价",
        "budget_sec": 5,
        "contract_id": payload.get("contract_id") or "contract-eval",
        "record_id": payload.get("record_id") or "record-eval",
        "seed": payload.get("seed"),
    }
    screening = screen("evaluation", {"has_indicator_matrix": True, "has_ahp": bool(payload.get("ahp")), "has_fuzzy": bool(payload.get("fuzzy"))})
    return _finish(None, {}, spec, file_meta, None, screening, run)


def analyze_optimization(model: dict, file_meta: dict | None = None) -> dict:
    file_meta = file_meta or {"file_id": "opt1", "given_name": "model.json", "format": "json"}
    run = run_optimization(model)
    spec = {
        "task": "optimization",
        "question": model.get("question") or "结构化优化",
        "budget_sec": model.get("time_limit_sec", 5),
        "contract_id": model.get("contract_id") or "contract-opt",
        "record_id": model.get("record_id") or "record-opt",
        "seed": model.get("seed"),
    }
    screening = screen("optimization", {"has_decision_model": True})
    return _finish(None, {}, spec, file_meta, None, screening, run)


def _finish(frame, roles, spec, file_meta, profile, screening, run) -> dict:
    prefs = pick_preferences(run.get("candidates") or [])
    run["preference_cards"] = {key: preference_summary(value) for key, value in prefs.items()}
    run["pareto"] = pareto_front(run.get("candidates") or [])
    run["weighted"] = optional_weighted(run.get("candidates") or [], spec.get("preference_weights"))
    columns = []
    sample_hash = None
    if frame is not None:
        columns = [spec.get("target"), spec.get("time_column"), spec.get("group_column"), *(run.get("features") or [])]
        columns = [column for column in columns if column]
        sample_hash = table_hash(frame, columns) if columns else table_hash(frame, list(frame.columns)[:1])
    record = build_selection_record(spec, screening, run, None if profile is None else profile.get("profile_id"), sample_hash)
    contract = build_input_contract(spec, file_meta)
    explanation = explain_run(run, screening)
    return {
        "ok": True,
        "explanation_banner": explanation.splitlines()[0],
        "explanation": explanation,
        "suggestions": {} if frame is None else suggest_roles(frame),
        "roles": roles,
        "profile": profile,
        "screening": screening,
        "run": run,
        "record": record,
        "contract": contract,
        "sample_sha256": sample_hash,
        "absolute_optimum_claimed": False,
        "ai_service": False,
    }


def _structure_run(task: str) -> dict:
    return {
        "task": task,
        "candidates": [],
        "warnings": list(STRUCTURE_NEEDS[task]),
        "protocol": {"name": "not_applicable", "rank": False, "folds": 0, "reason": "缺少可执行结构，不排名。", "std_available": False},
        "split": {"mode": "not_applicable"},
        "ranking_uses_test": False,
        "test_checked_ids": [],
        "test_check_count": 0,
        "statement": "只提供结构需求和讲义，没有实跑名次。",
        "features": [],
        "n_rows": None,
        "n_train": None,
        "n_test": 0,
    }


def _context(task: str, spec: dict, frame: pd.DataFrame, roles: dict) -> dict:
    return {
        "has_numeric_target": spec.get("target_kind") == "numeric",
        "has_time": spec.get("time_column") is not None,
        "has_group": spec.get("group_column") is not None,
        "enable_mlp": bool(spec.get("enable_mlp")),
        "enable_svr": bool(spec.get("enable_svr")),
        "has_decision_model": False,
        "has_indicator_matrix": False,
        "has_ahp": False,
        "has_fuzzy": False,
    }


def _profile_kwargs(file_meta: dict, extra: dict) -> dict:
    return {
        "file_id": file_meta.get("file_id", "file1"),
        "given_name": file_meta.get("given_name", "table"),
        "sheet_name": extra.get("sheet_name") or file_meta.get("sheet"),
        "other_sheets": extra.get("other_sheets") if extra.get("other_sheets") is not None else file_meta.get("other_sheets"),
        "join_report": extra.get("join_report") if "join_report" in extra else file_meta.get("join_report"),
        "units": extra.get("units"),
        "granularity": extra.get("granularity"),
        "contract_ref": extra.get("contract_ref"),
    }


def _role_name(roles: dict, role: str) -> str | None:
    found = [name for name, value in roles.items() if value == role]
    return found[0] if found else None


def _target_kind(frame: pd.DataFrame, target: str | None, task: str) -> str:
    if target is None:
        return "unknown"
    series = frame[target].dropna()
    if task == "regression" or task == "time_series":
        return "numeric"
    if task == "classification":
        return "binary" if series.nunique() == 2 else "multiclass"
    return "unknown"
