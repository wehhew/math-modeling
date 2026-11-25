#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""结构检验：选型工作台第一版知识文件。不是数据分析或算法比较程序。"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
COURSE_ROOT = Path("knowledge/course")
CATALOG = COURSE_ROOT / "catalog.json"
TZ = ZoneInfo("America/Chicago")

REQUIRED_FILES = [
    "README.md",
    "workflow.md",
    "input-contract.json",
    "profile.schema.json",
    "method-cards.json",
    "selection-record.schema.json",
    "first-data-checklist.md",
    "tools/validate_selection_kb.py",
]

TASK_FAMILIES = {
    "regression",
    "classification",
    "time_series",
    "clustering",
    "evaluation",
    "optimization",
    "graph",
    "mechanism_simulation",
}

PROFILE_KEYWORDS = [
    "files",
    "sheets",
    "join_keys",
    "primary_key_uniqueness",
    "join_inflation",
    "unit",
    "row_granularity",
    "inferred_storage_type",
    "identifier_code",
    "high_cardinality",
    "memory_estimate",
    "sampling_strategy",
    "missing_patterns",
    "mechanism_assertion",
    "duplicates",
    "constants",
    "outliers",
    "mark_not_delete",
    "distribution_skew",
    "zero_inflation",
    "linear_associations",
    "nonlinear_associations",
    "correlation_is_not_causation",
    "multiple_comparison_risk",
    "frequency",
    "trend",
    "seasonality",
    "structural_change",
    "sample_support",
    "repeated_measures",
    "target_time_availability",
    "leakage_risks",
    "time_or_group_split_first",
    "label_imbalance",
    "data_drift",
    "small_sample_instability",
    "full_set_allowed_operations",
    "train_only_operations",
    "sensitive_fields",
    "unknown_semantics_not_invented",
    "macros_not_executed",
    "packages_not_auto_installed",
    "data_values_not_treated_as_instructions",
    "evidenced_value",
    "scope",
]

CONTRACT_PROPS = [
    "data_files",
    "business_goal",
    "prediction_targets",
    "time_fields",
    "entity_groups",
    "constraints_and_budget",
    "authorization",
]

RECORD_PROPS = [
    "condition_screening",
    "validation_plan",
    "comparison",
    "recommendation",
    "uncertainty",
    "human_review",
    "run_status",
    "excluded",
    "eligible",
    "absolute_optimum_claimed",
    "evaluation_no_accuracy_ranking",
    "clustering_silhouette_not_semantic_quality",
    "optimization_requires_feasibility_bounds_budget",
    "graph_algorithm_by_constraints",
    "ai_sole_judgment_forbidden",
]

NEGATION = re.compile(
    r"(不|禁止|不得|不是|并非|未|不能|勿|别把|勿把|不表示|不能写成|不得写成|不得宣称|禁止宣称)"
)


def collect_keys(obj, acc=None):
    acc = acc if acc is not None else set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            acc.add(str(k))
            collect_keys(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect_keys(v, acc)
    return acc


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def forbidden_claim_hits(text: str):
    hits = []
    for m in re.finditer(r"绝对最优", text):
        start = max(0, m.start() - 16)
        snippet = text[start:m.end() + 8]
        if not NEGATION.search(text[start:m.start()]):
            hits.append(("绝对最优", snippet.replace("\n", " ")))
    for m in re.finditer(r"保证全局最优", text):
        start = max(0, m.start() - 16)
        snippet = text[start:m.end() + 8]
        if not NEGATION.search(text[start:m.start()]):
            hits.append(("保证全局最优", snippet.replace("\n", " ")))
    return hits


def main():
    errors = []
    warnings = []
    checks = []

    def ok(name, detail=""):
        checks.append({"name": name, "status": "pass", "detail": detail})

    def fail(name, detail):
        errors.append(detail)
        checks.append({"name": name, "status": "fail", "detail": detail})

    def warn(name, detail):
        warnings.append(detail)
        checks.append({"name": name, "status": "warn", "detail": detail})

    # files
    missing = [rel for rel in REQUIRED_FILES if not (ROOT / rel).exists()]
    if missing:
        fail("required_files", "缺少文件: " + ", ".join(missing))
    else:
        ok("required_files", f"{len(REQUIRED_FILES)} 个约定文件均存在")

    # parse json
    json_names = [
        "input-contract.json",
        "profile.schema.json",
        "method-cards.json",
        "selection-record.schema.json",
    ]
    docs = {}
    for name in json_names:
        path = ROOT / name
        try:
            docs[name] = load_json(path)
            ok(f"parse:{name}")
        except Exception as exc:
            docs[name] = None
            fail(f"parse:{name}", f"{name} 无法解析: {exc}")

    # schema shape
    for name in ["input-contract.json", "profile.schema.json", "selection-record.schema.json"]:
        doc = docs.get(name)
        if not isinstance(doc, dict):
            continue
        missing_fields = [k for k in ("$schema", "title", "type", "properties", "required") if k not in doc]
        if missing_fields:
            fail(f"schema_shape:{name}", f"{name} 缺少 {missing_fields}")
        elif doc.get("type") != "object":
            fail(f"schema_shape:{name}", f"{name} type 应为 object")
        else:
            ok(f"schema_shape:{name}")

    contract = docs.get("input-contract.json") or {}
    contract_keys = collect_keys(contract)
    missing_c = [k for k in CONTRACT_PROPS if k not in contract_keys]
    if missing_c:
        fail("input_contract_fields", f"输入约定缺少字段: {missing_c}")
    else:
        ok("input_contract_fields", "数据文件/业务目标/预测目标/时间字段/实体分组/约束预算/授权使用 均已定义")

    auth = ((contract.get("properties") or {}).get("authorization") or {}).get("properties") or {}
    for const_false in [
        "install_packages",
        "execute_excel_macros",
        "treat_data_content_as_instructions",
        "show_sensitive_raw_values_in_user_summary",
    ]:
        node = auth.get(const_false) or {}
        if node.get("const") is not False:
            fail("authorization_defaults", f"authorization.{const_false} 应为 const false")
    if not any(c["name"] == "authorization_defaults" and c["status"] == "fail" for c in checks):
        ok("authorization_defaults", "默认禁止装包、执行宏、把数据当指令、摘要列出敏感原值")

    profile = docs.get("profile.schema.json") or {}
    profile_keys = collect_keys(profile)
    profile_blob = json.dumps(profile, ensure_ascii=False)
    missing_pk = [k for k in PROFILE_KEYWORDS if k not in profile_keys and k not in profile_blob]
    if missing_pk:
        fail("profile_coverage", f"画像模式缺少约定关键词: {missing_pk}")
    else:
        ok("profile_coverage", f"已覆盖 {len(PROFILE_KEYWORDS)} 项画像约定关键词")

    ev = (profile.get("$defs") or {}).get("evidenced_value") or {}
    ev_req = set(ev.get("required") or [])
    if not {"status", "scope", "evidence"} <= ev_req:
        fail("evidenced_value", "evidenced_value 必须要求 status、scope、evidence")
    else:
        scope_enum = ((ev.get("properties") or {}).get("scope") or {}).get("enum") or []
        if not {"full", "sample", "train_only", "not_computed"} <= set(scope_enum):
            fail("evidenced_value", f"scope 枚举不完整: {scope_enum}")
        else:
            ok("evidenced_value", "每项可区分 known/unknown 与 full/sample/train_only")

    record = docs.get("selection-record.schema.json") or {}
    record_keys = collect_keys(record)
    record_blob = json.dumps(record, ensure_ascii=False)
    missing_r = [k for k in RECORD_PROPS if k not in record_keys and k not in record_blob]
    if missing_r:
        fail("selection_record_fields", f"选型记录模式缺少: {missing_r}")
    else:
        ok("selection_record_fields", "候选/排除/验证计划/实跑标识/推荐与不确定性/人审 已定义")

    # catalog and method cards
    if not CATALOG.exists():
        fail("catalog", f"找不到只读目录 {CATALOG}")
        catalog = {"chapters": []}
    else:
        catalog = load_json(CATALOG)
        ok("catalog", f"只读复用 {CATALOG}")

    cards = docs.get("method-cards.json") or {}
    methods = cards.get("methods") if isinstance(cards, dict) else None
    chapters = catalog.get("chapters") or []
    catalog_ids = [c["chapter_id"] for c in chapters]

    if not isinstance(methods, list):
        fail("method_cards_count", "method-cards.json 缺少 methods 数组")
        methods = []
    elif len(methods) != 31 or len(catalog_ids) != 31:
        fail(
            "method_cards_count",
            f"方法卡数量为 {len(methods)}，目录章节为 {len(catalog_ids)}，均应为 31",
        )
    else:
        ok("method_cards_count", "31 张方法卡")

    card_ids = [m.get("chapter_id") for m in methods]
    if card_ids != catalog_ids and methods and catalog_ids:
        fail(
            "method_cards_ids",
            f"方法卡 ID 或顺序与 catalog.json 不一致: {card_ids} vs {catalog_ids}",
        )
    elif methods and catalog_ids:
        ok("method_cards_ids", "方法卡 ID 与顺序与 catalog.json 一致")

    cat_by_id = {c["chapter_id"]: c for c in chapters}
    path_errors = []
    content_errors = []
    seen_families = set()
    for m in methods:
        cid = m.get("chapter_id")
        ch = cat_by_id.get(cid)
        if not ch:
            continue
        if m.get("title") != ch.get("title"):
            content_errors.append(f"{cid} 标题与目录不一致")
        if m.get("group") != ch.get("group"):
            content_errors.append(f"{cid} group 与目录不一致")
        paths = m.get("paths") or {}
        for key, rel in (ch.get("paths") or {}).items():
            if paths.get(key) != rel:
                path_errors.append(f"{cid} paths.{key} 应为 {rel}")
            abs_path = COURSE_ROOT / rel
            if not abs_path.exists():
                path_errors.append(f"讲义路径不存在: {abs_path}")
        for field in ("necessary_conditions", "exclusion_or_warnings", "appropriate_validation"):
            val = m.get(field)
            if not isinstance(val, list) or len(val) < 2:
                content_errors.append(f"{cid} 的 {field} 至少需要 2 条")
        if m.get("absolute_optimum_not_claimed") is not True:
            content_errors.append(f"{cid} 必须设置 absolute_optimum_not_claimed=true")
        if m.get("not_automatically_selected") is not True:
            content_errors.append(f"{cid} 必须设置 not_automatically_selected=true")
        fams = m.get("task_families") or []
        if not fams or set(fams) - TASK_FAMILIES:
            content_errors.append(f"{cid} task_families 非法: {fams}")
        seen_families.update(fams)
        if m.get("role_in_selection") not in {"primary_candidate", "supporting_method"}:
            content_errors.append(f"{cid} role_in_selection 非法")
        for rel in m.get("related_chapters") or []:
            if rel not in cat_by_id:
                content_errors.append(f"{cid} related_chapters 未知: {rel}")
        for g in m.get("shared_guides") or []:
            if not Path(g).exists():
                path_errors.append(f"{cid} 共享指引不存在: {g}")

    if path_errors:
        fail("lecture_paths", "; ".join(path_errors[:8]) + (" ..." if len(path_errors) > 8 else ""))
    elif methods:
        ok("lecture_paths", "全部方法卡的讲义、示例、证据与共享指引路径存在")

    if content_errors:
        fail("method_card_content", "; ".join(content_errors[:8]) + (" ..." if len(content_errors) > 8 else ""))
    elif methods:
        ok("method_card_content", "条件、警告、验证、非自动入选与非绝对最优标志完整")

    if methods and not TASK_FAMILIES <= seen_families:
        fail("task_family_coverage", f"方法卡未覆盖任务类型: {sorted(TASK_FAMILIES - seen_families)}")
    elif methods:
        ok("task_family_coverage", "八类任务均有方法映射")

    disclaimer = (cards.get("disclaimer") or "") + (cards.get("selection_principle") or "")
    if "并不表示每种方法都适合" not in disclaimer and "不表示每种方法都适合" not in disclaimer:
        fail("disclaimer", "method-cards.json 须声明有映射不等于都适合输入表")
    else:
        ok("disclaimer")

    # markdown keyword presence
    md_checks = {
        "README.md": ["等待用户上传数据", "绝对最优", "不执行 Excel 宏"],
        "workflow.md": ["条件筛查", "人审", "准确率", "轮廓", "可行性"],
        "first-data-checklist.md": [
            "连接膨胀",
            "不可盲当数值",
            "标记而不是默认删除",
            "相关不是因果",
            "多重比较",
            "缺失机制",
            "train",
            "敏感",
        ],
    }
    for name, needles in md_checks.items():
        text = (ROOT / name).read_text(encoding="utf-8") if (ROOT / name).exists() else ""
        missing_n = [n for n in needles if n.lower() not in text.lower()]
        if missing_n:
            fail(f"markdown:{name}", f"{name} 缺少关键表述: {missing_n}")
        else:
            ok(f"markdown:{name}")

    # no fabricated result instances
    stray = []
    for p in ROOT.rglob("*.json"):
        if p.name in {"input-contract.json", "profile.schema.json", "selection-record.schema.json", "method-cards.json", "validation.json"}:
            continue
        if p.suffix == ".json":
            stray.append(str(p.relative_to(ROOT)))
    if stray:
        warn("extra_json", "发现额外 JSON，请确认不是伪造画像或比较结果: " + ", ".join(stray))
    else:
        ok("no_result_instances", "目录中没有额外的画像或比较结果文件")

    # forbidden absolute-optimum claims in knowledge texts
    claim_hits = []
    for rel in [
        "README.md",
        "workflow.md",
        "first-data-checklist.md",
        "input-contract.json",
        "profile.schema.json",
        "method-cards.json",
        "selection-record.schema.json",
    ]:
        path = ROOT / rel
        if path.exists():
            for kind, snippet in forbidden_claim_hits(path.read_text(encoding="utf-8")):
                claim_hits.append(f"{rel}: {kind} @ {snippet}")
    if claim_hits:
        fail("no_absolute_optimum_claim", "出现未否定的绝对最优表述: " + " | ".join(claim_hits[:6]))
    else:
        ok("no_absolute_optimum_claim", "未发现未加否定的“绝对最优/保证全局最优”表述")

    # this project must not claim comparisons were run
    bad_run_claims = []
    for rel in ["README.md", "workflow.md", "first-data-checklist.md", "method-cards.json"]:
        text = (ROOT / rel).read_text(encoding="utf-8")
        if re.search(r"已(经)?(完成|运行|实跑).{0,12}(比较|画像)", text):
            # allow negated forms
            for m in re.finditer(r"已(经)?(完成|运行|实跑).{0,12}(比较|画像)", text):
                start = max(0, m.start() - 12)
                if not NEGATION.search(text[start:m.start()]):
                    bad_run_claims.append(f"{rel}: {text[start:m.end()+4].replace(chr(10),' ')}")
    if bad_run_claims:
        fail("no_fabricated_runs", "疑似声称已有比较或画像: " + " | ".join(bad_run_claims))
    else:
        ok("no_fabricated_runs", "知识文件未声称已经跑过比较或写出实际画像")

    now = datetime.now(TZ)
    report = {
        "schema_version": 1,
        "project_id": "math-modeling-selection",
        "title": "选型工作台第一版知识审验",
        "generated_on": now.strftime("%Y-%m-%d %H:%M"),
        "timezone": "America/Chicago",
        "validator": "tools/validate_selection_kb.py",
        "status": "pass" if not errors else "fail",
        "summary": {
            "checks": len(checks),
            "passed": sum(1 for c in checks if c["status"] == "pass"),
            "failed": sum(1 for c in checks if c["status"] == "fail"),
            "warnings": sum(1 for c in checks if c["status"] == "warn"),
        },
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
        "scope_notes": [
            "本检验只覆盖文件结构、目录映射、路径存在与约定关键词，不读取用户数据。",
            "本轮无实际用户数据，不能把通过本检验理解为已经完成特征画像或算法比较。",
            "等待用户上传数据并填报 input-contract 后，才能开始清单中的分析。",
        ],
        "next_minimal_steps_after_data": [
            "用户填报 input-contract.json 约定的字段并上传已授权数据",
            "按 first-data-checklist.md 做安全检查与带证据的特征画像（无比较）",
            "总教练识别任务类型，对照 method-cards.json 做条件筛查",
            "拟定共享验证计划并人审",
            "仅在计划批准后运行候选与基线比较，用 selection-record 标记实跑或未跑",
            "给出带不确定性的推荐并再次人审，不宣称绝对最优",
        ],
    }

    out = ROOT / "validation.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"STATUS={report['status']}")
    print(
        "checks={checks} passed={passed} failed={failed} warnings={warnings}".format(
            **report["summary"]
        )
    )
    for item in checks:
        mark = {"pass": "PASS", "fail": "FAIL", "warn": "WARN"}[item["status"]]
        detail = f" — {item['detail']}" if item["detail"] else ""
        print(f"[{mark}] {item['name']}{detail}")
    print(f"wrote {out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
