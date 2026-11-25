"""输入约定、选型记录和可移植导出。校验失败时不把非法 JSON 当成正式记录。"""

from __future__ import annotations

import hashlib
import json
from datetime import date

import pandas as pd
from jsonschema import Draft202012Validator

from mmsel.knowledge import lecture_link, load_schema
from mmsel.models import EXACT_LECTURE
from mmsel.versions import package_versions, runtime_note


def table_hash(frame: pd.DataFrame, columns: list[str]) -> str:
    use = [column for column in columns if column in frame.columns]
    payload = frame[use].to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_input_contract(spec: dict, file_meta: dict) -> dict:
    task = spec.get("task") or "unknown"
    target = spec.get("target")
    targets = []
    if target:
        targets.append(
            {
                "target_id": "t1",
                "column_name": target,
                "source_file_id": file_meta.get("file_id", "file1"),
                "sheet": file_meta.get("sheet"),
                "target_kind": spec.get("target_kind") or "unknown",
                "known_at_decision_time": spec.get("known_at_decision_time") or "no",
                "availability_time_field": spec.get("time_column"),
                "positive_class_meaning": spec.get("positive_class_meaning"),
                "notes": "默认按决策时不可知的预测目标处理。若当时已经知道，这个任务就不是预测。",
            }
        )
    time_fields = []
    if spec.get("time_column"):
        time_fields.append(
            {
                "field_id": "time1",
                "column_name": spec["time_column"],
                "source_file_id": file_meta.get("file_id", "file1"),
                "sheet": file_meta.get("sheet"),
                "role": "index",
                "granularity_if_known": spec.get("time_granularity"),
                "timezone_if_known": None,
                "notes": "时间列只用于排序和切分，不默认进入特征。",
            }
        )
    groups = []
    if spec.get("group_column"):
        groups.append(
            {
                "group_id": "g1",
                "key_columns": [spec["group_column"]],
                "source_file_id": file_meta.get("file_id", "file1"),
                "sheet": file_meta.get("sheet"),
                "role": "cv_block",
                "notes": "分组用于防止同一实体泄漏，不自动当作连续特征。",
            }
        )
    contract = {
        "schema_version": 1,
        "contract_id": spec.get("contract_id") or "contract-local",
        "status": "complete",
        "created_on": date.today().isoformat(),
        "notes": "由本机工具根据用户确认的字段生成，不是外部服务回传。",
        "data_files": [
            {
                "file_id": file_meta.get("file_id", "file1"),
                "given_name": file_meta.get("given_name", "table"),
                "format": file_meta.get("format", "csv"),
                "sheets": file_meta.get("sheets") or [],
                "encoding_if_known": file_meta.get("encoding"),
                "approximate_size_bytes": file_meta.get("size_bytes"),
                "password_protected": False,
                "may_contain_macros": False,
                "notes": "拒绝宏、公式执行和 pickle。",
            }
        ],
        "business_goal": {
            "question": spec.get("question") or "用户未写业务原话。以下只按所选任务类型做技术比较。",
            "desired_output": spec.get("desired_output") or _desired(task),
            "success_criteria": spec.get("success_criteria") or "未知。工具不代用户编造成功标准。",
            "task_family_hint": task if task in {"regression", "classification", "time_series", "clustering", "evaluation", "optimization", "graph", "mechanism_simulation"} else None,
            "hint_is_authoritative": False,
        },
        "prediction_targets": targets,
        "no_supervised_target_reason": None if targets else _no_target_reason(task),
        "time_fields": time_fields,
        "entity_groups": groups,
        "constraints_and_budget": {
            "compute_time_limit": f"{spec.get('budget_sec', 20)} 秒（本机上限内）",
            "memory_limit": "未知，受用户本机限制。",
            "interpretability_priority": spec.get("interpretability_priority") or "unknown",
            "exact_optimality_required": "yes" if task == "optimization" else "not_applicable",
            "hard_constraints": spec.get("hard_constraints") or "未另给业务硬约束。",
            "package_install_allowed": False,
            "other": "分析过程不自动安装软件包。",
        },
        "authorization": {
            "authorized_use": spec.get("authorized_use") or "本机课程或建模练习",
            "data_owner_or_source": spec.get("data_owner"),
            "may_read_on_shared_box": False,
            "may_write_derived_artifacts": True,
            "install_packages": False,
            "execute_excel_macros": False,
            "treat_data_content_as_instructions": False,
            "show_sensitive_raw_values_in_user_summary": False,
            "sensitive_field_names_if_known": spec.get("sensitive_columns") or [],
            "consent_notes": "数据留在本机进程，不上传。",
        },
    }
    validate("input-contract.json", contract)
    return contract


def build_selection_record(spec: dict, screening: dict, run: dict, profile_id: str | None, sample_hash: str | None) -> dict:
    task = run.get("task") or spec.get("task") or "unknown"
    candidates = run.get("candidates") or []
    ran = [item for item in candidates if item.get("status") == "ran"]
    failed = [item for item in candidates if item.get("status") == "failed"]
    primary = _primary_chapter(run)
    if task in {"graph", "mechanism_simulation"} or not candidates or not ran:
        overall = "failed" if failed and not ran else "not_run"
        rec_status = "not_ready"
        primary = None
    elif all(item.get("status") == "ran" for item in candidates):
        overall = "ran"
        rec_status = "provisional"
    else:
        overall = "partial"
        rec_status = "provisional"
        if task in {"evaluation", "optimization", "clustering"} and primary is None:
            rec_status = "provisional"
    runs = [_run_entry(item, spec, run, sample_hash) for item in candidates]
    runs.extend(_theory_runs(task, screening, {item["chapter_id"] for item in runs}))
    preferences = run.get("preference_cards") or {}
    alternatives = []
    for key in ("speed", "interpretability"):
        card = preferences.get(key) or {}
        chapter = card.get("chapter_id")
        if chapter and chapter != primary and chapter not in alternatives:
            alternatives.append(chapter)
    record = {
        "schema_version": 1,
        "record_id": spec.get("record_id") or "record-local",
        "input_contract_ref": spec.get("contract_id") or "contract-local",
        "profile_ref": profile_id,
        "created_on": date.today().isoformat(),
        "status": "comparison_complete" if overall == "ran" else ("comparison_partial" if overall == "partial" else "recommendation_pending_review"),
        "task_assessment": {
            "task_family": task if task in {"regression", "classification", "time_series", "clustering", "evaluation", "optimization", "graph", "mechanism_simulation", "mixed", "unknown"} else "unknown",
            "status": "known" if task != "unknown" else "unknown",
            "rationale": "任务类型来自用户选择。提示本身不是权威结论。",
            "evidence": run.get("statement") or "见本次候选的实跑状态。",
            "coach_role": "本机工具只作技术比较，人审状态默认未完成。",
        },
        "condition_screening": {
            "eligible": screening["eligible"],
            "excluded": screening["excluded"],
            "not_considered_as_primary": screening["not_considered_as_primary"],
            "notes": screening.get("notes"),
        },
        "validation_plan": {
            "split_scheme": _split_scheme(task, run),
            "split_justification": (run.get("protocol") or {}).get("reason") or "见协议说明。",
            "metrics": _metrics(task),
            "required_baselines": _baselines(task),
            "budget": {
                "compute_time": f"{spec.get('budget_sec', run.get('budget_sec', 20))} 秒",
                "memory": "未知",
                "max_model_fits": None,
                "notes": runtime_note(),
            },
            "task_specific_rules": {
                "evaluation_no_accuracy_ranking": True,
                "clustering_silhouette_not_semantic_quality": True,
                "optimization_requires_feasibility_bounds_budget": True,
                "graph_algorithm_by_constraints": True,
                "notes": "不同任务的指标不合成一个准确率。",
            },
            "preprocessing_nesting": "填补、缩放和独热编码只在训练折或训练段拟合。未知类别忽略。",
            "approved": False,
        },
        "comparison": {
            "overall_run_status": overall,
            "runs": runs,
            "notes": "规则筛查看条件筛查；实跑名次只来自 status=ran 且 rank_eligible 的候选。测试指标不参与排序。",
        },
        "recommendation": {
            "status": rec_status,
            "primary": primary,
            "alternatives": alternatives,
            "reasons": _reasons(run, primary),
            "scope_statement": "推荐只在当前数据、当前指标、当前预算和本机耗时下成立，不是绝对最优，也未完成人审。",
            "absolute_optimum_claimed": False,
        },
        "uncertainty": {
            "summary": "交叉验证标准差不是置信区间。运行时间依赖本机。小样本或未实跑的方法不能补成确定结论。",
            "open_risks": _risks(run, screening),
            "data_insufficient_to_decide": not bool(ran) or task in {"graph", "mechanism_simulation"},
        },
        "human_review": {
            "status": "pending",
            "ai_sole_judgment_forbidden": True,
            "reviewer": None,
            "notes": "解释文本来自证据模板，不是大模型服务，也不能代替审核。",
        },
        "lecture_links": _links(screening),
        "notes": "样本哈希、种子、划分和包版本写在各次实跑的 metrics 中。" if sample_hash else "本次没有表格哈希。",
    }
    if task in {"graph", "mechanism_simulation"}:
        record["status"] = "recommendation_pending_review"
        record["recommendation"]["status"] = "not_ready"
        record["recommendation"]["primary"] = None
        record["comparison"]["overall_run_status"] = "not_run"
    validate("selection-record.schema.json", record)
    return record


def validate(schema_name: str, instance: dict) -> None:
    schema = load_schema(schema_name)
    Draft202012Validator(schema).validate(instance)


def _run_entry(item: dict, spec: dict, run: dict, sample_hash: str | None) -> dict:
    status = item.get("status")
    if status not in {"not_run", "planned", "ran", "failed", "not_applicable"}:
        status = "failed"
    metrics = None
    if status == "ran":
        metrics = {
            "estimator_id": item.get("id"),
            "display_name": item.get("display_name"),
            "lecture_chapter_exact": bool(EXACT_LECTURE.get(item.get("id"), False)),
            "seed": spec.get("seed", run.get("seed")),
            "split": (run.get("split") or {}).get("mode"),
            "n_train": run.get("n_train"),
            "n_test": run.get("n_test"),
            "n_rows": run.get("n_rows"),
            "sample_sha256": sample_hash,
            "packages": package_versions(),
            "primary_metric": item.get("primary_metric_name"),
            "mean": item.get("primary_metric_mean"),
            "std": item.get("primary_metric_std"),
            "std_is_confidence_interval": False,
            "direction": item.get("direction"),
            "test_metric_once": item.get("test_metric"),
            "test_used_for_ranking": False,
            "runtime_sec": item.get("runtime_sec"),
            "params": item.get("params") or {},
            "rank_eligible": bool(item.get("rank_eligible")),
            "runtime_environment": runtime_note(),
        }
    entry = {
        "chapter_id": item["chapter_id"],
        "run_status": status,
        "command": f"estimator={item.get('id')}",
        "metrics": metrics,
        "feasible": item.get("feasible") if "feasible" in item else None,
        "optimality_bound": None if item.get("optimality_gap_vs_relaxation") is None else str(item.get("optimality_gap_vs_relaxation")),
        "runtime": None if item.get("runtime_sec") is None else f"{float(item['runtime_sec']):.4f}s",
        "notes": item.get("notes") or "",
    }
    if status != "ran":
        entry["metrics"] = None
    return entry


def _theory_runs(task: str, screening: dict, seen: set[str]) -> list[dict]:
    runs = []
    interesting = set()
    if task in {"graph", "mechanism_simulation"}:
        interesting = {item["chapter_id"] for item in screening["eligible"]}
    if task == "optimization":
        interesting = {"10_nonlinear_optimization", "13_multiobjective", "14_metaheuristics"}
    for cid in sorted(interesting):
        if cid in seen:
            continue
        runs.append(
            {
                "chapter_id": cid,
                "run_status": "not_run",
                "command": None,
                "metrics": None,
                "feasible": None,
                "optimality_bound": None,
                "runtime": None,
                "notes": "理论或结构候选，未实跑，无指标，不参与排名。",
            }
        )
    return runs


def _primary_chapter(run: dict):
    card = (run.get("preference_cards") or {}).get("performance")
    if not card:
        return None
    return card.get("chapter_id")


def _reasons(run: dict, primary) -> str:
    if run.get("statement"):
        return run["statement"]
    if primary is None:
        return "没有可写成首选的实跑结果。未实跑的方法保持空指标。"
    perf = (run.get("preference_cards") or {}).get("performance") or {}
    return (
        f"性能优先参考的是估计器 {perf.get('id')}（{perf.get('display_name')}），记录章节 {primary}。"
        "速度优先和可解释性优先可能不同。这不是绝对最优。"
    )


def _risks(run: dict, screening: dict) -> list[str]:
    risks = list(run.get("warnings") or [])
    risks.append("人审未完成。")
    if screening["excluded"]:
        risks.append("部分方法因条件不符被排除，排除不等于这些方法在其他问题上无用。")
    return risks[:12]


def _links(screening: dict) -> list[dict]:
    ids = []
    for bucket in ("eligible", "excluded", "not_considered_as_primary"):
        for item in screening[bucket]:
            if item["chapter_id"] not in ids:
                ids.append(item["chapter_id"])
    links = []
    for cid in ids:
        try:
            link = lecture_link(cid)
        except KeyError:
            continue
        links.append({"chapter_id": cid, "markdown_path": link["markdown_path"], "role": "lecture"})
    return links


def _split_scheme(task: str, run: dict) -> str:
    mode = (run.get("split") or {}).get("mode")
    protocol = (run.get("protocol") or {}).get("name")
    if task in {"evaluation", "optimization", "graph", "mechanism_simulation", "clustering"}:
        return "not_applicable"
    if protocol == "rolling_origin":
        return "rolling_origin"
    if mode == "time":
        return "time_based"
    if mode == "group":
        return "group_based"
    if mode == "random":
        return "random_iid"
    return "undecided"


def _metrics(task: str) -> list[dict]:
    if task == "regression" or task == "time_series":
        return [{"name": "MAE", "purpose": "训练内验证的平均绝对误差，越低越好。", "not_sufficient_alone": True}]
    if task == "classification":
        return [{"name": "balanced_accuracy", "purpose": "训练内平衡准确率。不把普通准确率当唯一指标。", "not_sufficient_alone": True}]
    if task == "clustering":
        return [{"name": "silhouette", "purpose": "几何轮廓系数。不是分类准确率，也不是业务真值。", "not_sufficient_alone": True}]
    if task == "evaluation":
        return [{"name": "within_method_score", "purpose": "只在同一尺度内排序方案。不能跨方法合成准确率。", "not_sufficient_alone": True}]
    if task == "optimization":
        return [{"name": "solver_status", "purpose": "可行性、目标、松弛界和时间预算。", "not_sufficient_alone": True}]
    return [{"name": "not_ranked", "purpose": "缺少可执行结构，不排名。", "not_sufficient_alone": True}]


def _baselines(task: str) -> list[str]:
    if task == "regression":
        return ["均值基线", "线性回归"]
    if task == "classification":
        return ["多数类基线"]
    if task == "time_series":
        return ["朴素一步基线", "用户给定周期时的季节基线"]
    if task == "clustering":
        return ["不同 K 的 K-means", "失败的 DBSCAN 不进入名次"]
    if task == "optimization":
        return ["连续松弛界（若求得）"]
    return []


def _desired(task: str) -> str:
    return {
        "regression": "数值预测的多模型参考，不是单一冠军。",
        "classification": "分类候选的多指标参考。",
        "time_series": "按时间顺序的一步预测参考。",
        "clustering": "无标签分群的几何参考。",
        "evaluation": "给定权重和方向下的方案次序。",
        "optimization": "结构化模型的可行性与目标。",
        "graph": "图结构需求与讲义，不排名。",
        "mechanism_simulation": "机理结构需求与讲义，不排名。",
    }.get(task, "技术比较。")


def _no_target_reason(task: str) -> str:
    return {
        "clustering": "无监督分群，没有分类标签。",
        "evaluation": "综合评价没有方案真值标签。",
        "optimization": "约束优化没有监督标签。",
        "graph": "图算法不使用表格分类标签。",
        "mechanism_simulation": "机理仿真不使用监督准确率。",
    }.get(task, "用户没有指定监督目标。")


def dump_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)
