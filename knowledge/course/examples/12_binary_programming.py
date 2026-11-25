#!/usr/bin/env python3
"""章节ID: 12_binary_programming
依赖: 标准库 + numpy（可选 scipy.optimize.milp）
运行: python3 examples/12_binary_programming.py
【合成示例】教学假设数据，非实测。
"""

from __future__ import annotations

import itertools
import sys

import numpy as np


def try_milp():
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp

        return milp, LinearConstraint, Bounds
    except ImportError:
        return None, None, None


def main() -> None:
    print("CHAPTER=12_binary_programming")
    print("SYNTHETIC=1")
    print(f"python={sys.version.split()[0]}")
    print(f"numpy={np.__version__}")
    milp, LinearConstraint, Bounds = try_milp()
    print(f"scipy_milp_available={milp is not None}")

    # 0-1 是整数规划在变量取值 {0,1} 时的特例，不是另一套无关理论。
    # 【合成示例】三个备选项目，逻辑与预算
    profit = (9, 11, 7)  # 万元
    cost = (4, 6, 5)  # 万元
    budget = 10
    print("\n=== project_selection 0-1 with logic ===")
    print("profit_wan_yuan=", profit, "cost_wan_yuan=", cost, "budget=", budget)
    print("logic: x2 <= x1  (project 2 only if project 1)")
    print("choice: x1+x2+x3 <= 2  (at most two projects)")

    rows = []
    for bits in itertools.product([0, 1], repeat=3):
        x1, x2, x3 = bits
        logic_ok = x2 <= x1
        choice_ok = x1 + x2 + x3 <= 2
        cost_sum = cost[0] * x1 + cost[1] * x2 + cost[2] * x3
        budget_ok = cost_sum <= budget
        feas = logic_ok and choice_ok and budget_ok
        z = profit[0] * x1 + profit[1] * x2 + profit[2] * x3
        rows.append((bits, feas, logic_ok, choice_ok, budget_ok, cost_sum, z))
        print(
            f"  x={bits} logic={int(logic_ok)} at_most_two={int(choice_ok)} "
            f"cost={cost_sum} budget_ok={int(budget_ok)} feas={int(feas)} z={z if feas else 'n/a'}"
        )
    feas_rows = [r for r in rows if r[1]]
    opt = max(feas_rows, key=lambda t: t[6])
    print(f"binary_opt x={opt[0]} cost={opt[5]} profit={opt[6]}")
    print(f"feasibility_check: logic {opt[0][1]}<={opt[0][0]}, sum={sum(opt[0])}<=2, cost={opt[5]}<={budget}")

    # big-M：设施开停 + 产量
    # max 3 y - 10 z,  0 <= y <= M z,  y <= 8,  z in {0,1}
    # 有效界 M=8（产能，吨）；过大的 M 使松弛变弱并有数值风险
    print("\n=== bigM facility ===")
    print("y production (ton), z open (0-1), profit 3 yuan/ton, fixed cost 10 yuan, capacity 8 ton")

    def relax_and_enum(M, integer_z=True):
        best = None
        # 对整数 z 只枚举 0,1；松弛则扫描 z 网格以展示弱界
        zvals = [0.0, 1.0] if integer_z else np.linspace(0, 1, 21)
        recs = []
        for z in zvals:
            y_ub = min(8.0, M * z)
            y = max(0.0, y_ub)  # 目标对 y 为正，取上界
            obj = 3 * y - 10 * z
            recs.append((z, y, obj, y_ub))
            if best is None or obj > best[2]:
                best = (z, y, obj)
        return best, recs

    best_int, _ = relax_and_enum(M=8, integer_z=True)
    print(f"integer_opt_valid_M8 z={best_int[0]} y={best_int[1]} obj={best_int[2]}")
    for M in (8.0, 1e3, 1e6, 1e8):
        best_r, recs = relax_and_enum(M, integer_z=False)
        # 连续松弛最优（解析）：y=min(8, M z), obj=3 min(8,Mz)-10z
        # 若 M 很大，可取很小的 z=8/M, y=8, obj=24-80/M ≈ 24，虚假地接近“不付固定成本却满产”
        z_frac = 8.0 / M
        obj_frac = 3 * 8 - 10 * z_frac
        print(
            f"relaxation M={M:g}: grid_best z={best_r[0]:.8g} y={best_r[1]:.8g} obj={best_r[2]:.8g}; "
            f"analytic_z=8/M={z_frac:.8g} obj={obj_frac:.8g} (integer_opt_was_{best_int[2]})"
        )
    print("bigM_risk: valid M equals a true bound (capacity 8). Huge M weakens the LP relaxation")
    print("and can make z~8/M numerically indistinguishable from 0 in floating point.")

    if milp is not None:
        # 项目选择
        c = -np.array(profit, dtype=float)
        A = np.array(
            [
                [4.0, 6.0, 5.0],  # cost
                [0.0, 1.0, 0.0],  # x2 - x1 <= 0  ->  -x1 + x2 <= 0
                [1.0, 1.0, 1.0],
            ]
        )
        # fix second row: -x1 + x2 <= 0
        A[1] = np.array([-1.0, 1.0, 0.0])
        bu = np.array([10.0, 0.0, 2.0])
        r = milp(
            c=c,
            constraints=LinearConstraint(A, -np.inf, bu),
            integrality=np.ones(3),
            bounds=Bounds([0, 0, 0], [1, 1, 1]),
        )
        print(f"scipy_milp_projects success={r.success} status={r.status} x={r.x} profit={-r.fun} gap={r.mip_gap}")
        # 设施 big-M=8
        # vars: y, z ; max 3y-10z -> min -3y+10z
        A2 = np.array([[1.0, -8.0], [1.0, 0.0]])  # y - 8z <= 0, y <= 8
        r2 = milp(
            c=np.array([-3.0, 10.0]),
            constraints=LinearConstraint(A2, -np.inf, np.array([0.0, 8.0])),
            integrality=np.array([0, 1]),
            bounds=Bounds([0, 0], [8, 1]),
        )
        print(f"scipy_milp_bigM success={r2.success} status={r2.status} yz={r2.x} obj={-r2.fun} gap={r2.mip_gap}")
    else:
        print("SCIPY_SKIPPED_milp: full 0-1 enumeration is the primary solver.")

    print("\nDONE")


if __name__ == "__main__":
    main()
