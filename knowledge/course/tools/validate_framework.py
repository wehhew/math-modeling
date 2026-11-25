#!/usr/bin/env python3
"""Validate the GRO-6 course skeleton (not chapter bodies)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ERRORS: list[str] = []
WARNINGS: list[str] = []

REQUIRED_FILES = [
    "README.md",
    "standards.md",
    "review-plan.md",
    "catalog.json",
    "coverage.json",
    "assignments.json",
    "docs/learning-suggestions.md",
    "docs/method-index.md",
    "schema/evidence.schema.json",
    "schema/chapter-structure.md",
    "templates/chapter.md",
    "templates/example.py",
    "templates/evidence.json",
    "tools/validate_framework.py",
    "tools/review_chapters.py",
    "tools/build_html.py",
    "html/README.md",
    "html/assets/style.css",
    "reviews/README.md",
]

EXPECTED_ROLES = {
    "writing": ["01_ahp", "02_fuzzy", "03_topsis", "23_grey_relation", "24_pearson"],
    "statistics": ["05_regression", "06_time_series", "08_markov", "16_fitting", "17_normalization", "18_pca", "19_kmeans"],
    "computing": ["04_neural_network", "07_nn_forecast", "20_svm", "21_random_forest", "22_decision_tree", "29_ode", "30_cellular_automata", "31_monte_carlo"],
    "models": ["09_linear_programming", "10_nonlinear_optimization", "11_integer_programming", "12_binary_programming", "13_multiobjective", "14_metaheuristics"],
    "coach": ["15_interpolation", "25_shortest_path", "26_tsp", "27_mst", "28_max_flow"],
}

EXPECTED_AGENTS = {
    "writing": "42d1a90d-8c74-47d9-8e27-d2e95e2f3503",
    "statistics": "6a93fc98-3ec8-4900-9aa4-5037ddee41e0",
    "computing": "55a53801-4e34-4138-91a7-8345a5ebc77b",
    "models": "80a8dfb1-8a7e-49dc-9c48-568c9cf8ca6a",
    "coach": "0e82474d-bb8e-4c86-aa33-ccb2be0682f8",
}


def err(msg: str) -> None:
    ERRORS.append(msg)


def main() -> int:
    for rel in REQUIRED_FILES:
        if not (ROOT / rel).is_file() or (ROOT / rel).stat().st_size == 0:
            err(f"缺少或为空：{rel}")

    # must not be the old library
    if ROOT.name != "math-modeling-course":
        err(f"课程根目录名应为 math-modeling-course，实际为 {ROOT}")

    try:
        catalog = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))
        coverage = json.loads((ROOT / "coverage.json").read_text(encoding="utf-8"))
        assignments = json.loads((ROOT / "assignments.json").read_text(encoding="utf-8"))
        schema = json.loads((ROOT / "schema/evidence.schema.json").read_text(encoding="utf-8"))
    except Exception as exc:
        err(f"JSON 解析失败：{exc}")
        catalog = coverage = assignments = schema = None

    if catalog and assignments and coverage:
        chapters = catalog.get("chapters") or []
        ids = [c.get("chapter_id") for c in chapters]
        if len(chapters) != 31:
            err(f"catalog 章节数应为 31，实际 {len(chapters)}")
        if len(ids) != len(set(ids)):
            err("catalog 中 chapter_id 不唯一")
        if ids != sorted(ids, key=lambda x: int(str(x).split("_")[0])):
            err("catalog 章节未按编号排序")

        roles = (assignments.get("roles") or {})
        for role, expected in EXPECTED_ROLES.items():
            got = (roles.get(role) or {}).get("chapters") or []
            if got != expected:
                err(f"{role} 分工与约定不符：{got}")
            aid = (roles.get(role) or {}).get("agent_id")
            if aid != EXPECTED_AGENTS[role]:
                err(f"{role} agent_id 应为 {EXPECTED_AGENTS[role]}，实际 {aid}")

        by_role: dict[str, list[str]] = {}
        for c in chapters:
            by_role.setdefault(c.get("author_role"), []).append(c.get("chapter_id"))
            foci = c.get("review_foci") or []
            if len(foci) < 2:
                err(f"{c.get('chapter_id')} 缺少 review_foci")
            paths = c.get("paths") or {}
            for key in ("markdown", "example", "evidence"):
                if key not in paths:
                    err(f"{c.get('chapter_id')} 缺少 paths.{key}")
        for role, expected in EXPECTED_ROLES.items():
            if by_role.get(role) != expected:
                err(f"catalog 中 {role} 的章节列表与约定不符")

        topics = coverage.get("user_topics_mapped") or []
        topic_ids = [t.get("chapter_id") for t in topics]
        if set(topic_ids) != set(ids):
            err("coverage 的用户主题与 catalog 章节集合不一致")
        if len(topics) != 31:
            err(f"coverage 主题数应为 31，实际 {len(topics)}")

        required = schema.get("required") if schema else []
        for field in ("chapter_id", "inputs", "expected_outputs", "references", "code_ran"):
            if field not in required:
                err(f"evidence schema 未把 {field} 列为 required")

    # templates should not be submitted as chapter bodies
    for folder in ("chapters", "examples", "evidence"):
        extras = [
            p for p in (ROOT / folder).iterdir()
            if p.is_file() and p.name not in {".gitkeep"} and not p.name.startswith("_")
        ]
        # pending submissions are OK later; skeleton phase just reports count
        # no error if empty

    result = {
        "ok": not ERRORS,
        "errors": ERRORS,
        "warnings": WARNINGS,
        "root": str(ROOT),
        "phase": "skeleton_and_review_plan",
    }
    out = ROOT / "reviews" / "framework-validation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if ERRORS:
        print("FRAMEWORK_VALIDATION_FAIL")
        for e in ERRORS:
            print("ERROR:", e)
        return 1
    print("FRAMEWORK_VALIDATION_OK")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
