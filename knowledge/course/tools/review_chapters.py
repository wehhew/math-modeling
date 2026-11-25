#!/usr/bin/env python3
"""Review submitted chapters against catalog, standards, and evidence schema.

This script performs structural and heuristic checks. Semantic correctness
still needs human review (see review-plan.md). It does not invent pass records
when files are missing.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTION_PATTERNS = {
    "一、功能与用法": re.compile(r"^#{1,3}\s*一、\s*功能(与用法|用法)", re.M),
    "二、原理": re.compile(r"^#{1,3}\s*二、\s*原理", re.M),
    "三、使用场景": re.compile(r"^#{1,3}\s*三、\s*使用场景", re.M),
    "四、示例": re.compile(r"^#{1,3}\s*四、\s*示例", re.M),
}
HAN_RE = re.compile(r"[\u4e00-\u9fff]")
URL_RE = re.compile(r"https?://[^\s\]）)]+")

# Heuristic flags: if a focus keyword family is absent, warn for human review.
FOCUS_HINTS = {
    "01_ahp": [r"一致性", r"RI|随机一致性"],
    "02_fuzzy": [r"隶属", r"概率"],
    "03_topsis": [r"效益|成本|方向", r"规范化|归一|尺度"],
    "04_neural_network": [r"过拟合|局限", r"07|预测"],
    "05_regression": [r"拟合", r"预测", r"因果|相关"],
    "06_time_series": [r"平稳", r"差分", r"验证|划分|泄漏"],
    "07_nn_forecast": [r"泄漏|划分|切分", r"基线"],
    "08_markov": [r"齐次|时齐", r"状态"],
    "09_linear_programming": [r"约束", r"不可行|无界|最优"],
    "10_nonlinear_optimization": [r"非凸|局部最优", r"全局"],
    "11_integer_programming": [r"整数", r"0-1|四舍五入|松弛"],
    "12_binary_programming": [r"0-1|二元", r"整数规划"],
    "13_multiobjective": [r"Pareto|帕累托", r"权重"],
    "14_metaheuristics": [r"全局", r"种子|复现"],
    "15_interpolation": [r"拟合", r"外推"],
    "16_fitting": [r"回归|预测", r"残差|过拟合"],
    "17_normalization": [r"训练", r"测试|验证"],
    "18_pca": [r"方差", r"预测"],
    "19_kmeans": [r"尺度|归一|标准化", r"局部最优|球形"],
    "20_svm": [r"分类|回归", r"聚类"],
    "21_random_forest": [r"训练", r"测试|泛化"],
    "22_decision_tree": [r"过拟合|剪枝", r"划分"],
    "23_grey_relation": [r"因果", r"Pearson|皮尔逊"],
    "24_pearson": [r"因果", r"线性"],
    "25_shortest_path": [r"Dijkstra|迪杰斯特拉", r"负"],
    "26_tsp": [r"最小生成树|MST", r"哈密顿|回路|巡回"],
    "27_mst": [r"最短路|TSP|旅行商", r"连通"],
    "28_max_flow": [r"最小割", r"容量"],
    "29_ode": [r"初值|边值", r"误差|步长"],
    "30_cellular_automata": [r"元胞自动机", r"同步|边界"],
    "31_monte_carlo": [r"1\s*/\s*sqrt|1/√|平方根|sqrt", r"种子"],
}


def zh_chars(text: str) -> int:
    return len(HAN_RE.findall(text))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def review_one(ch: dict) -> dict:
    cid = ch["chapter_id"]
    md_path = ROOT / ch["paths"]["markdown"]
    ev_path = ROOT / ch["paths"]["evidence"]
    py_path = ROOT / ch["paths"]["example"]
    rec = {
        "chapter_id": cid,
        "title": ch.get("title"),
        "author_role": ch.get("author_role"),
        "status": "missing",
        "errors": [],
        "flags": [],
        "zh_chars": 0,
        "files": {
            "markdown": md_path.is_file(),
            "evidence": ev_path.is_file(),
            "example": py_path.is_file(),
        },
    }
    if not md_path.is_file() and not ev_path.is_file() and not py_path.is_file():
        rec["status"] = "awaiting_submission"
        return rec

    if not md_path.is_file():
        rec["errors"].append("缺少章节 Markdown")
    if not ev_path.is_file():
        rec["errors"].append("缺少 evidence JSON")

    text = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    if text:
        rec["zh_chars"] = zh_chars(text)
        if rec["zh_chars"] < 1200:
            rec["errors"].append(f"汉字约 {rec['zh_chars']}，可能过短（目标约 1500–2500，复杂章可更长）")
        elif rec["zh_chars"] < 1500:
            rec["flags"].append(f"汉字约 {rec['zh_chars']}，略少于建议下限，请人工判断是否缺步骤")
        for name, pat in SECTION_PATTERNS.items():
            if not pat.search(text):
                rec["errors"].append(f"未检测到主节：{name}")
        if "【合成示例】" not in text and "合成" not in text:
            rec["flags"].append("正文可能未标明合成示例或数据来源")
        if not URL_RE.search(text):
            rec["flags"].append("正文中未发现 http(s) 参考文献链接")
        for i, hint in enumerate(FOCUS_HINTS.get(cid, []), 1):
            if not re.search(hint, text):
                rec["flags"].append(f"可能未覆盖 review focus 模式 {i}：{hint}")
        if cid == "20_svm":
            if re.search(r"SVM.{0,12}聚类|聚类分析", text) and not re.search(r"支持向量聚类|SVC", text):
                rec["errors"].append("提及聚类时未把支持向量聚类作为独立拓展")
            if not re.search(r"分类", text):
                rec["errors"].append("SVM 章未明确讨论分类（主体应为监督分类/回归）")
        if cid == "30_cellular_automata" and "元胞自动机" not in text:
            rec["errors"].append("未使用规范名称「元胞自动机」")

    evidence = None
    if ev_path.is_file():
        try:
            evidence = load_json(ev_path)
        except json.JSONDecodeError as exc:
            rec["errors"].append(f"evidence 无法解析：{exc}")
    if evidence is not None:
        for field in ("chapter_id", "title", "author_role", "example_kind", "synthetic_data", "code_ran", "inputs", "expected_outputs", "reproduction_steps", "references"):
            if field not in evidence:
                rec["errors"].append(f"evidence 缺少字段：{field}")
        if evidence.get("chapter_id") != cid:
            rec["errors"].append("evidence.chapter_id 与目录 ID 不一致")
        if evidence.get("author_role") != ch.get("author_role"):
            rec["errors"].append("evidence.author_role 与分工不一致")
        refs = evidence.get("references") or []
        if not refs:
            rec["errors"].append("evidence 无参考文献")
        for ref in refs:
            url = (ref or {}).get("url", "")
            if not str(url).startswith("http"):
                rec["errors"].append(f"参考文献 URL 无效：{url}")
            if "example.invalid" in str(url):
                rec["errors"].append("参考文献仍是模板占位 URL")
        kind = evidence.get("example_kind")
        code_ran = bool(evidence.get("code_ran"))
        if kind in {"python", "both"} and not py_path.is_file():
            rec["errors"].append("example_kind 声明需要脚本，但缺少 examples/<ID>.py")
        if code_ran and not py_path.is_file():
            rec["errors"].append("code_ran=true 但没有脚本")
        if py_path.is_file():
            src = py_path.read_text(encoding="utf-8")
            try:
                ast.parse(src)
            except SyntaxError as exc:
                rec["errors"].append(f"示例脚本语法错误：{exc}")
            if "NotImplementedError" in src and "将本模板替换" in src:
                rec["errors"].append("示例脚本仍是模板")
            if not code_ran:
                rec["flags"].append("有脚本但 code_ran=false；正文不得把未跑输出写成已验证结果")

    if rec["errors"]:
        rec["status"] = "needs_revision"
    elif rec["status"] != "awaiting_submission":
        rec["status"] = "ready_for_human_review"
    return rec


def main() -> int:
    catalog = load_json(ROOT / "catalog.json")
    coverage = load_json(ROOT / "coverage.json")
    results = [review_one(ch) for ch in catalog["chapters"]]
    counts = {
        "awaiting_submission": 0,
        "ready_for_human_review": 0,
        "needs_revision": 0,
        "missing": 0,
    }
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    report = {
        "ok_structural": all(r["status"] in {"ready_for_human_review", "awaiting_submission"} for r in results)
        and counts["awaiting_submission"] != 31,
        "all_submitted": counts["awaiting_submission"] == 0 and counts.get("missing", 0) == 0,
        "counts": counts,
        "chapters": results,
        "cross_cutting_checks": coverage.get("cross_cutting_checks"),
        "note": "结构检查通过不等于内容通过。交叉项与公式正确性须人工按 review-plan.md 复算。若 31 章均未交稿，ok_structural 为 false，属于等待状态而非骨架失败。",
    }
    if counts["awaiting_submission"] == 31:
        report["ok_structural"] = False
        report["phase"] = "awaiting_submissions"

    out = ROOT / "reviews" / "coverage-validation.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("REVIEW_STATUS")
    print(json.dumps(counts, ensure_ascii=False))
    print(f"wrote {out}")
    # Exit 0 in waiting state so skeleton preparation is not treated as a crash.
    # Exit 1 only when submitted files fail structural checks.
    if counts["needs_revision"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
