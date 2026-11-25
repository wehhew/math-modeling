#!/usr/bin/env python3
"""章节ID: 13_multiobjective
依赖: 标准库 + numpy
运行: python3 examples/13_multiobjective.py
【合成示例】教学假设方案点，非实测。
"""

from __future__ import annotations

import sys

import numpy as np


def dominates_min(a, b, tol=1e-12):
    """a 在最小化意义下支配 b：各分量都 <= 且至少一处严格 <。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.all(a <= b + tol) and np.any(a < b - tol)


def pareto_min(points):
    names = list(points)
    pareto = []
    for i, ni in enumerate(names):
        if any(dominates_min(points[nj], points[ni]) for nj in names if nj != ni):
            continue
        pareto.append(ni)
    return pareto


def main() -> None:
    print("CHAPTER=13_multiobjective")
    print("SYNTHETIC=1")
    print(f"python={sys.version.split()[0]}")
    print(f"numpy={np.__version__}")

    # 五个方案，两个最小化目标（例如：工期天、成本万元）——【合成示例】
    pts = {
        "A": (0.0, 4.0),
        "B": (2.0, 2.5),  # Pareto 但不受支撑（加权和找不到）
        "C": (4.0, 0.0),
        "D": (3.0, 3.0),  # 被支配
        "E": (1.0, 5.0),  # 被 A 支配
    }
    print("\n=== discrete_bicriteria (minimize both) ===")
    for k, v in pts.items():
        print(f"  {k}: f1={v[0]} (day) f2={v[1]} (10k yuan)")

    P = pareto_min(pts)
    print(f"pareto_set={P}")
    for k, v in pts.items():
        dom_by = [j for j, w in pts.items() if j != k and dominates_min(w, v)]
        print(f"  {k} dominated_by={dom_by or 'none'}")

    # 加权和：min w1 f1 + w2 f2, w>0
    print("\n=== weighted_sum ===")
    weights = [(1, 1), (1, 2), (2, 1), (1, 10), (10, 1), (3, 2), (2, 3), (4, 3), (3, 4)]
    winners = {}
    for w1, w2 in weights:
        scores = {k: w1 * v[0] + w2 * v[1] for k, v in pts.items()}
        best = min(scores, key=scores.get)
        winners[best] = winners.get(best, []) + [(w1, w2, scores[best])]
        print(f"  weights=({w1},{w2}) scores={ {k: scores[k] for k in pts} } winner={best}")
    print(f"weighted_sum_winners={sorted(winners)}")
    print("weighted_sum_never_selects_B_uniquely: B is unsupported (nonconvex dent)")
    # 解析：B 胜出需 2w1+2.5w2 < 4 w2 且 2w1+2.5w2 < 4 w1
    # => 2w1 < 1.5 w2 => 4w1 < 3w2,  and  2.5 w2 < 2 w1 => 5w2 < 4w1  矛盾
    print("proof: 2w1+2.5w2 < 4w2 and < 4w1 cannot hold simultaneously for w1,w2>0")

    # ε-约束：min f1 s.t. f2 <= eps
    print("\n=== epsilon_constraint min f1 s.t. f2<=eps ===")
    for eps in (5.0, 4.0, 3.0, 2.5, 2.0, 0.0, -0.1):
        cand = {k: v for k, v in pts.items() if v[1] <= eps + 1e-12}
        if not cand:
            print(f"  eps={eps}: infeasible")
            continue
        best = min(cand, key=lambda k: (cand[k][0], cand[k][1]))
        print(f"  eps={eps}: feasible={list(cand)} winner={best} {cand[best]}")
    print("epsilon_constraint_finds_B: yes, at eps=2.5 (works on nonconvex front)")

    # 分层（词典序）：先 min f1，再在最优集上 min f2
    print("\n=== lexicographic / hierarchical ===")
    f1min = min(v[0] for v in pts.values())
    layer = {k: v for k, v in pts.items() if abs(v[0] - f1min) < 1e-12}
    lex = min(layer, key=lambda k: layer[k][1])
    print(f"lex_min_f1_then_f2: first_min_f1={f1min} layer={layer} result={lex} {pts[lex]}")
    f2min = min(v[1] for v in pts.values())
    layer2 = {k: v for k, v in pts.items() if abs(v[1] - f2min) < 1e-12}
    lex2 = min(layer2, key=lambda k: layer2[k][0])
    print(f"lex_min_f2_then_f1: first_min_f2={f2min} layer={layer2} result={lex2} {pts[lex2]}")
    print("lexicographic returns an endpoint, not the whole tradeoff curve")

    # 尺度：把 f2 放大 100 倍后等权
    print("\n=== scale_effect equal weights ===")
    scores_scaled = {k: 1 * v[0] + 1 * (100 * v[1]) for k, v in pts.items()}
    best_s = min(scores_scaled, key=scores_scaled.get)
    print(f"equal_weights_on (f1, 100*f2) scores={scores_scaled} winner={best_s}")
    print("do_not_treat_one_weighted_solution_as_the_only_objective_truth")

    # 权衡曲线：Pareto 点按 f1 排序
    front = sorted((pts[k][0], pts[k][1], k) for k in P)
    print(f"tradeoff_curve_points={front}")

    print("\n=== relation to single-objective ===")
    print("single_objective is the special case of one f; scalarization turns a multiobjective query into single-objective LPs/NPs")
    print("the scalarized solution is one compromise, not the entire Pareto set unless weights/eps are swept")

    print("\nDONE")


if __name__ == "__main__":
    main()
