"""结构化线性/整数/0-1 模型。不从普通表格猜测决策模型。"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import LinearConstraint, Bounds, milp

from mmsel.errors import UserFacingError
from mmsel.models import CHAPTER_OF, DISPLAY_NAME, INTERPRETABILITY, estimator_note, interpretability_source

STATUS_TEXT = {
    0: "optimal",
    1: "time_limit",
    2: "infeasible",
    3: "unbounded",
}


def run_optimization(model: dict) -> dict:
    if not isinstance(model, dict) or "variables" not in model or "objective" not in model:
        raise UserFacingError("请提交结构化决策模型（变量、目标、约束）。普通数据表不能自动变成规划模型。")
    variables = list(model.get("variables") or [])
    if not variables:
        raise UserFacingError("模型没有决策变量。")
    names = []
    integrality = []
    lower = []
    upper = []
    kinds = []
    for item in variables:
        name = str(item.get("name") or "")
        if not name or name in names:
            raise UserFacingError("变量名必须唯一且非空。")
        kind = item.get("type", "continuous")
        if kind not in {"continuous", "integer", "binary"}:
            raise UserFacingError(f"变量「{name}」的类型必须是 continuous、integer 或 binary。")
        names.append(name)
        kinds.append(kind)
        if kind == "binary":
            integrality.append(1)
            lower.append(0.0)
            upper.append(1.0)
        elif kind == "integer":
            integrality.append(1)
            lower.append(_bound(item.get("lb"), 0.0))
            upper.append(_bound(item.get("ub"), np.inf))
        else:
            integrality.append(0)
            lower.append(_bound(item.get("lb"), 0.0))
            upper.append(_bound(item.get("ub"), np.inf))
        if lower[-1] > upper[-1]:
            raise UserFacingError(f"变量「{name}」的下界大于上界。")
    sense = model.get("sense", "minimize")
    if sense not in {"minimize", "maximize"}:
        raise UserFacingError("目标方向必须是 minimize 或 maximize。")
    objective = model.get("objective") or {}
    c = np.array([float(objective.get(name, 0.0)) for name in names], dtype=float)
    c_solver = c if sense == "minimize" else -c
    rows = []
    lhs = []
    rhs = []
    cons_names = []
    for idx, cons in enumerate(model.get("constraints") or []):
        coef = cons.get("coefs") or {}
        row = [float(coef.get(name, 0.0)) for name in names]
        op = cons.get("sense")
        value = float(cons.get("rhs"))
        if op == "<=":
            rows.append(row)
            lhs.append(-np.inf)
            rhs.append(value)
        elif op == ">=":
            rows.append(row)
            lhs.append(value)
            rhs.append(np.inf)
        elif op == "==":
            rows.append(row)
            lhs.append(value)
            rhs.append(value)
        else:
            raise UserFacingError("约束方向只接受 <=、>= 或 ==。")
        cons_names.append(str(cons.get("name") or f"c{idx+1}"))
    bounds = Bounds(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))
    constraints = None
    if rows:
        constraints = LinearConstraint(np.asarray(rows, dtype=float), np.asarray(lhs, dtype=float), np.asarray(rhs, dtype=float))
    time_limit = float(model.get("time_limit_sec", 5))
    if time_limit <= 0:
        raise UserFacingError("时间预算必须为正。超时后不会把未证明最优的解写成最优。")
    time_limit = min(time_limit, 30.0)
    started = time.perf_counter()
    result = milp(
        c=c_solver,
        integrality=np.asarray(integrality, dtype=int),
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit, "disp": False},
    )
    elapsed = time.perf_counter() - started
    status = STATUS_TEXT.get(int(result.status), "not_proven")
    solution = None if result.x is None else {name: float(value) for name, value in zip(names, result.x)}
    objective_value = None
    if result.fun is not None and status in {"optimal", "time_limit"} and solution is not None:
        objective_value = float(result.fun if sense == "minimize" else -result.fun)
    relaxation = _relax(c_solver, bounds, constraints, sense, time_limit)
    gap = None
    if (
        objective_value is not None
        and relaxation.get("objective") is not None
        and status == "optimal"
    ):
        gap = abs(objective_value - relaxation["objective"])
    if status == "optimal" and solution is not None:
        for name, kind, value in zip(names, kinds, (solution[name] for name in names)):
            if kind in {"integer", "binary"} and abs(value - round(value)) > 1e-5:
                status = "not_proven"
                solution = None
                objective_value = None
                break
            if value < lower[names.index(name)] - 1e-6 or value > upper[names.index(name)] + 1e-6:
                status = "not_proven"
                solution = None
                objective_value = None
                break
    chapter, model_id = _chapter(kinds)
    proven = status == "optimal"
    feasible = proven
    notes = _status_note(status)
    candidate = {
        "id": model_id,
        "display_name": DISPLAY_NAME[model_id],
        "chapter_id": chapter,
        "status": "not_run" if status not in {"optimal", "infeasible", "unbounded"} else "ran",
        "origin": "本次实跑" if proven else ("求解结论，不是最优方案" if status in {"infeasible", "unbounded"} else "未证明最优"),
        "rank_eligible": False,
        "primary_metric_name": "objective",
        "primary_metric_mean": objective_value if proven else None,
        "primary_metric_std": None,
        "std_is_confidence_interval": False,
        "direction": "lower_better" if sense == "minimize" else "higher_better",
        "runtime_sec": float(elapsed),
        "interpretability": INTERPRETABILITY[model_id],
        "interpretability_source": interpretability_source(model_id),
        "premises": [estimator_note(model_id), "模型由用户结构化给出，不是从表格猜出来的。"],
        "risks": [notes, "非线性规划和元启发式本次不执行，也不与这个求解结果排成实跑名次。"],
        "notes": notes,
        "test_metric": None,
        "test_used_for_ranking": False,
        "params": {"sense": sense, "time_limit_sec": time_limit, "solver": "scipy.optimize.milp/HiGHS"},
        "solver_status": status,
        "proven_optimal": proven,
        "feasible": feasible,
        "solution": solution if proven or status in {"infeasible", "unbounded"} else None,
        "objective": objective_value if proven else None,
        "relaxation": relaxation,
        "optimality_gap_vs_relaxation": gap,
        "constraints": cons_names,
    }
    theory = []
    for theory_id, chapter_id, title in (
        ("nlp", "10_nonlinear_optimization", "非线性优化"),
        ("multiobjective", "13_multiobjective", "多目标优化"),
        ("metaheuristic", "14_metaheuristics", "元启发式"),
    ):
        theory.append(
            {
                "id": theory_id,
                "display_name": title,
                "chapter_id": chapter_id,
                "status": "not_run",
                "origin": "理论未实跑",
                "rank_eligible": False,
                "primary_metric_name": None,
                "primary_metric_mean": None,
                "primary_metric_std": None,
                "std_is_confidence_interval": False,
                "runtime_sec": None,
                "interpretability": 2,
                "interpretability_source": "定性说明：本次没有执行该算法，因此没有可解释性实验。",
                "premises": ["理论候选。"],
                "risks": ["未执行，不进入实跑名次。"],
                "notes": "本版本不执行非线性规划、多目标非加权求解或元启发式，所以不与 LP/MILP 比名次。",
                "test_metric": None,
                "test_used_for_ranking": False,
                "params": {},
            }
        )
    return {
        "task": "optimization",
        "candidates": [candidate, *theory],
        "solver_status": status,
        "feasible": proven,
        "proven_optimal": proven,
        "objective": objective_value if proven else None,
        "unproven_incumbent": None if proven else objective_value,
        "solution": solution if proven else None,
        "relaxation": relaxation,
        "optimality_gap_vs_relaxation": gap,
        "runtime_sec": float(elapsed),
        "time_limit_sec": time_limit,
        "warnings": [
            "只求解用户写明的线性或整数线性模型。",
            "超时或未证明最优时，状态保持 time_limit / not_proven，不改写成最优。",
        ],
        "protocol": {
            "name": "solver_status",
            "rank": False,
            "reason": "优化报告可行性、目标和界，不与另一类算法合成准确率。",
            "std_available": False,
        },
        "split": {"mode": "not_applicable"},
        "ranking_uses_test": False,
        "test_check_count": 0,
        "test_checked_ids": [],
        "seed": model.get("seed"),
        "n_rows": None,
        "n_train": None,
        "n_test": 0,
        "target": None,
        "features": [],
        "statement": notes,
    }


def _bound(value, default):
    if value is None:
        return float(default)
    return float(value)


def _relax(c_solver, bounds, constraints, sense, time_limit) -> dict:
    result = milp(
        c=c_solver,
        integrality=np.zeros(len(c_solver), dtype=int),
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit, "disp": False},
    )
    status = STATUS_TEXT.get(int(result.status), "not_proven")
    objective = None
    if result.fun is not None and status == "optimal":
        objective = float(result.fun if sense == "minimize" else -result.fun)
    return {"status": status, "objective": objective, "note": "全部变量改为连续后的松弛界。整数模型才可能与原问题不同。"}


def _chapter(kinds: list[str]) -> tuple[str, str]:
    if any(kind == "binary" for kind in kinds) and all(kind in {"binary", "continuous"} for kind in kinds):
        if any(kind == "binary" for kind in kinds) and not any(kind == "integer" for kind in kinds):
            if all(kind == "binary" for kind in kinds) or any(kind == "binary" for kind in kinds):
                return "12_binary_programming", "binary"
    if any(kind in {"integer", "binary"} for kind in kinds):
        if any(kind == "binary" for kind in kinds) and not any(kind == "integer" for kind in kinds):
            return "12_binary_programming", "binary"
        return "11_integer_programming", "milp"
    return "09_linear_programming", "lp"


def _status_note(status: str) -> str:
    if status == "optimal":
        return "求解器报告最优。这只对当前线性/整数模型成立，不是所有算法里的绝对最优。"
    if status == "infeasible":
        return "模型不可行。这是可行性结论，不是代码异常。"
    if status == "unbounded":
        return "模型无界。不能给出有限最优值。"
    if status == "time_limit":
        return "达到时间预算，最优性未被证明。未证明的解不能写成最优。"
    return "求解器没有给出已证明的最优状态。"
