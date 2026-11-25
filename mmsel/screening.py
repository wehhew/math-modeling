"""31 张方法卡的条件筛查。有映射不等于适合当前表，也不等于已经实跑。"""

from __future__ import annotations

from mmsel.knowledge import methods

SUPPORTING_WHEN_MATCHED = {
    "15_interpolation": "插值需要低噪声节点，不作为带验证的预测主方法。",
    "16_fitting": "拟合不等于留出验证后的预测比较。",
    "17_normalization": "归一化是预处理，不单独参加主模型排名。",
    "18_pca": "主成分是降维配套，不单独当作预测或聚类冠军。",
    "24_pearson": "相关分析用于画像。相关不是因果，也不进入预测名次。",
    "23_grey_relation": "灰色关联本次不实跑，只作为评价配套的理论候选，不进实跑名次。",
}


def screen(task: str, context: dict | None = None) -> dict:
    context = context or {}
    eligible, excluded, not_primary = [], [], []
    for card in methods():
        cid = card["chapter_id"]
        bucket, entry = _decide(card, task, context)
        if bucket == "eligible":
            eligible.append(entry)
        elif bucket == "not_primary":
            not_primary.append(entry)
        else:
            excluded.append(entry)
    ids = [item["chapter_id"] for item in eligible + excluded + not_primary]
    if len(ids) != 31 or len(set(ids)) != 31:
        raise RuntimeError("方法卡筛查没有覆盖全部 31 章。")
    return {
        "eligible": eligible,
        "excluded": excluded,
        "not_considered_as_primary": not_primary,
        "notes": "规则筛查不等于实跑排名。图、机理、未执行的优化启发式不进入实跑名次。",
    }


def _decide(card: dict, task: str, context: dict) -> tuple[str, dict]:
    cid = card["chapter_id"]
    families = set(card["task_families"])
    matched = task in families
    if cid == "26_tsp" and task == "optimization":
        matched = False
    if cid in SUPPORTING_WHEN_MATCHED and matched:
        return "not_primary", _exclusion(cid, SUPPORTING_WHEN_MATCHED[cid], "supporting_not_primary")
    if task == "regression":
        return _regression(cid, matched, context)
    if task == "classification":
        return _classification(cid, matched, context)
    if task == "time_series":
        return _time(cid, matched, context)
    if task == "clustering":
        return _cluster(cid, matched)
    if task == "evaluation":
        return _evaluation(cid, matched, context)
    if task == "optimization":
        return _optimization(cid, matched, context)
    if task == "graph":
        return _graph(cid, matched)
    if task == "mechanism_simulation":
        return _mechanism(cid, matched)
    return "excluded", _exclusion(cid, "任务类型尚未确定，不能从方法名称里挑一个来跑。", "task_unknown")


def _regression(cid, matched, context):
    if cid in {"05_regression", "21_random_forest", "22_decision_tree"} and matched:
        if not context.get("has_numeric_target", True):
            return "excluded", _exclusion(cid, "没有可用的数值目标。", "missing_target")
        return "eligible", _candidate(cid, "candidate", "有数值目标，且将按训练内验证比较，而不是看训练拟合。")
    if cid == "20_svm":
        if context.get("enable_svr"):
            return "eligible", _candidate(cid, "candidate", "已打开支持向量回归开关，仍受预算限制。")
        return "not_primary", _exclusion(cid, "支持向量回归可实跑，但默认预算不纳入。分类任务才会默认跑线性 SVM。", "optional_not_in_budget")
    if cid == "04_neural_network":
        if context.get("enable_mlp"):
            return "eligible", _candidate(cid, "supporting", "已打开小型多层感知机。它不是默认必跑，也不是绝对更优。")
        return "not_primary", _exclusion(cid, "神经网络默认不跑，避免在小预算下长时间训练。", "optional_not_in_budget")
    if cid in {"06_time_series", "07_nn_forecast"}:
        return "excluded", _exclusion(cid, "当前任务是回归而不是时序。若要利用时间顺序，请改跑时序任务，以免使用随机验证。", "wrong_validation_scheme")
    if not matched:
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    return "not_primary", _exclusion(cid, "该方法不作为本次回归主比较。", "not_primary")


def _classification(cid, matched, context):
    if cid in {"20_svm", "21_random_forest", "22_decision_tree"} and matched:
        return "eligible", _candidate(cid, "candidate", "有分类标签。排序指标是平衡准确率，不是单独的准确率。")
    if cid == "05_regression":
        return "not_primary", _exclusion(cid, "逻辑回归会作为可执行扩展参与比较，但回归讲义本身不是分类主方法。", "extension_not_chapter")
    if cid == "04_neural_network":
        if context.get("enable_mlp"):
            return "eligible", _candidate(cid, "supporting", "已打开小型分类网络。")
        return "not_primary", _exclusion(cid, "分类网络默认不跑。", "optional_not_in_budget")
    if not matched:
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    return "not_primary", _exclusion(cid, "不作为分类主方法。", "not_primary")


def _time(cid, matched, context):
    if cid == "06_time_series":
        if not context.get("has_time", True):
            return "excluded", _exclusion(cid, "没有时间列，不能做时序切分。", "missing_time")
        return "eligible", _candidate(cid, "baseline", "将实跑朴素基线、用户给定周期时的季节基线，以及只用过去目标的滞后回归。")
    if cid == "07_nn_forecast":
        return "not_primary", _exclusion(cid, "神经网络预测默认不实跑，只保留讲义。打开开关也不会把它写成已证明最优。", "optional_not_executed")
    if cid == "08_markov":
        return "excluded", _exclusion(cid, "没有可操作的状态和转移结构。不会把数值列猜成马尔可夫链，也不排名。", "missing_state_structure")
    if cid in {"05_regression", "21_random_forest", "22_decision_tree", "20_svm"}:
        return "not_primary", _exclusion(cid, "这些监督模型不在时序任务里做随机交叉验证。滞后树/岭回归若实跑，协议仍属于时间序列。", "no_random_cv")
    if not matched:
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    return "not_primary", _exclusion(cid, "不作为时序主方法。", "not_primary")


def _cluster(cid, matched):
    if cid == "19_kmeans" and matched:
        return "eligible", _candidate(cid, "candidate", "无标签分群。可同时实跑 DBSCAN；样本不大时实跑层次聚类。它们都不是分类准确率。")
    if not matched:
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    return "not_primary", _exclusion(cid, "不作为聚类主方法。", "not_primary")


def _evaluation(cid, matched, context):
    if cid == "03_topsis" and matched:
        if not context.get("has_indicator_matrix", True):
            return "excluded", _exclusion(cid, "没有带方向的指标矩阵。", "missing_matrix")
        return "eligible", _candidate(cid, "candidate", "需要用户给出效益/成本方向和显式权重。没有标签，不用准确率比较。")
    if cid == "01_ahp":
        if context.get("has_ahp"):
            return "eligible", _candidate(cid, "sensitivity", "已提供判断矩阵。一致性不够时不使用其权重排名。")
        return "excluded", _exclusion(cid, "未提供成对判断矩阵，不能从指标数值反推 AHP。", "missing_judgments")
    if cid == "02_fuzzy":
        if context.get("has_fuzzy"):
            return "eligible", _candidate(cid, "sensitivity", "已提供隶属度。隶属度不会被当成概率或准确率。")
        return "excluded", _exclusion(cid, "未提供隶属度和评语，不做模糊评价。", "missing_membership")
    if not matched:
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    return "not_primary", _exclusion(cid, "不作为评价主方法。", "not_primary")


def _optimization(cid, matched, context):
    if not context.get("has_decision_model"):
        if matched or cid in {"09_linear_programming", "10_nonlinear_optimization", "11_integer_programming", "12_binary_programming", "13_multiobjective", "14_metaheuristics"}:
            return "excluded", _exclusion(cid, "普通数据表不能变成完整决策模型。请另行提交变量、目标和约束。", "missing_decision_model")
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    if cid == "09_linear_programming":
        return "eligible", _candidate(cid, "candidate", "若变量全是连续线性，将实跑并报告状态。")
    if cid == "11_integer_programming":
        return "eligible", _candidate(cid, "candidate", "若含整数变量，将实跑并给出连续松弛界（若求得）。")
    if cid == "12_binary_programming":
        return "eligible", _candidate(cid, "candidate", "若含 0-1 变量，将按 0-1/混合整数实跑。")
    if cid in {"10_nonlinear_optimization", "13_multiobjective", "14_metaheuristics"}:
        return "not_primary", _exclusion(cid, "理论候选。本版本不执行，不与已求解的线性/整数模型排实跑名次。", "theory_not_executed")
    if not matched:
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    return "not_primary", _exclusion(cid, "不作为本次优化主方法。", "not_primary")


def _graph(cid, matched):
    if cid in {"25_shortest_path", "26_tsp", "27_mst", "28_max_flow"} and matched:
        return "eligible", _candidate(
            cid,
            "candidate",
            "任务类型匹配，但当前没有可计算的图结构。只给出结构需求和讲义，不实跑、不排名。",
        )
    if not matched:
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    return "not_primary", _exclusion(cid, "不作为图任务主方法。", "not_primary")


def _mechanism(cid, matched):
    if cid in {"29_ode", "30_cellular_automata", "31_monte_carlo"} and matched:
        return "eligible", _candidate(
            cid,
            "candidate",
            "任务类型匹配，但缺少方程、规则或抽样模型。只给出结构需求和讲义，不实跑、不排名。",
        )
    if not matched:
        return "excluded", _exclusion(cid, "任务类型与该方法卡不一致。", "task_mismatch")
    return "not_primary", _exclusion(cid, "不作为机理仿真主方法。", "not_primary")


def _candidate(cid: str, role: str, why: str) -> dict:
    return {
        "chapter_id": cid,
        "role": role,
        "why_eligible": why,
        "remaining_risks": "即使进入候选，也只在本次数据、指标和预算下比较，不称绝对最优。",
        "conditions_checked": [why],
    }


def _exclusion(cid: str, reason: str, rule_id: str) -> dict:
    return {"chapter_id": cid, "reason": reason, "rule_id": rule_id, "evidence": reason}


STRUCTURE_NEEDS = {
    "graph": [
        "需要明确的顶点、边、方向（有向或无向）、权或容量，以及起点/终点或遍历要求。",
        "权是否允许为负、是否必须访问全部顶点、容量与守恒，都会改变该用最短路、最小生成树、最大流还是旅行商。",
        "本工具不从普通列名编造边集，因此不给实跑名次。讲义见对应章节。",
    ],
    "mechanism_simulation": [
        "微分方程需要状态、右端项、参数、初值和时间范围。",
        "元胞自动机需要格点、邻域和更新规则。",
        "蒙特卡洛需要可抽样的随机模型和停止规则，而不是一张没有生成机制的结果表。",
        "这些结构缺失时只返回讲义，不编排名。",
    ],
    "optimization": [
        "需要决策变量、变量类型、目标系数、约束系数与右端，而不是只给一张业务表。",
    ],
}
