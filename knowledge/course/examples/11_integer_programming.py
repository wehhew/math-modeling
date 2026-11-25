#!/usr/bin/env python3
"""章节ID: 11_integer_programming
依赖: 标准库 + numpy（可选 scipy.optimize.linprog / milp）
运行: python3 examples/11_integer_programming.py
【合成示例】教学假设数据，非实测。
"""

from __future__ import annotations

import math
import sys

import numpy as np

TOL = 1e-9


def try_scipy():
    linprog = milp = LinearConstraint = Bounds = None
    try:
        from scipy.optimize import linprog

        return_linprog = linprog
    except ImportError:
        return_linprog = None
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError:
        milp = LinearConstraint = Bounds = None
    return return_linprog, milp, LinearConstraint, Bounds


def feasible_int(x, y, cap=11):
    return x >= 0 and y >= 0 and 3 * x + 2 * y <= cap + 1e-12


def main() -> None:
    print("CHAPTER=11_integer_programming")
    print("SYNTHETIC=1")
    print(f"python={sys.version.split()[0]}")
    print(f"numpy={np.__version__}")
    linprog, milp, LinearConstraint, Bounds = try_scipy()
    print(f"scipy_linprog_available={linprog is not None}")
    print(f"scipy_milp_available={milp is not None}")

    # 【合成示例】纯整数：max 6x + 5y  s.t. 3x+2y <= 11, x,y >= 0 整数
    # 单位：x,y 为件数（件），目标为利润（元），约束为原料（千克）
    print("\n=== pure_IP enumeration ===")
    records = []
    for x in range(0, 6):
        for y in range(0, 8):
            ok = feasible_int(x, y)
            z = 6 * x + 5 * y
            records.append((x, y, ok, z))
            if ok:
                print(f"  feasible ({x}, {y}) z={z}")
    feas = [r for r in records if r[2]]
    opt = max(feas, key=lambda t: t[3])
    print(f"pure_IP_optimum x={opt[0]} y={opt[1]} z={opt[3]}")
    print(f"feasibility_check_opt: 3*{opt[0]}+2*{opt[1]}={3*opt[0]+2*opt[1]} <= 11")

    # LP 松弛：沿 3x+2y=11, z=6x+5y=6*(11-2y)/3 + 5y = 22 + y, 故 y 越大越好
    # y<=11/2=5.5, x=0, z=27.5
    y_lp, x_lp, z_lp = 5.5, 0.0, 27.5
    print(f"LP_relaxation_opt x={x_lp} y={y_lp} z={z_lp}")

    # 四舍五入反例
    y_round = int(round(y_lp))  # 6 或 5? 5.5 rounds to even 6 in banker's, or 6 in conventional
    # 明确两种常见取整
    print(f"nearest_int_candidates: floor={math.floor(y_lp)} ceil={math.ceil(y_lp)} python_round={round(y_lp)}")
    for y_try, label in [(6, "round_or_ceil_5.5_to_6"), (5, "truncate_or_round_down_to_5")]:
        ok = feasible_int(0, y_try)
        z = 6 * 0 + 5 * y_try
        print(f"rounding_{label}: (0,{y_try}) feasible={ok} z={z if ok else 'INFEASIBLE'}")
    print("rounding_counterexample: (0,6) infeasible; (0,5) feasible z=25, but integer opt is (1,4) z=26")
    print("do_not_round_LP_and_stop")

    # 混合整数：y 整数，x 连续
    print("\n=== MIP y_integer_x_continuous ===")
    mip_best = None
    for y in range(0, 8):
        # 3x <= 11-2y, x>=0
        if 11 - 2 * y < -TOL:
            continue
        x = (11 - 2 * y) / 3.0  # 最优时原料用尽（目标对 x 系数为正当 11-2y>=0）
        if x < -TOL:
            continue
        x = max(0.0, x)
        z = 6 * x + 5 * y
        print(f"  MIP y={y} x*={x:.12g} z={z:.12g} resource={3*x+2*y:.12g}")
        if mip_best is None or z > mip_best[2]:
            mip_best = (x, y, z)
    print(f"MIP_optimum x={mip_best[0]:.12g} y={mip_best[1]} z={mip_best[2]:.12g}")
    print("relation: 0-1 programming is the special case of IP with each integer variable bounded in {0,1}")
    print("pure_IP vs MIP: tightening x to integer cuts (1/3,5) z=27 down to (1,4) z=26")

    if linprog is not None:
        r = linprog(c=[-6.0, -5.0], A_ub=[[3.0, 2.0]], b_ub=[11.0], bounds=[(0, None), (0, None)], method="highs")
        print(f"scipy_LP_relax success={r.success} status={r.status} x={r.x} profit={-r.fun}")
        assert abs(-r.fun - 27.5) < 1e-8
    if milp is not None:
        c = np.array([-6.0, -5.0])
        cons = LinearConstraint(np.array([[3.0, 2.0]]), -np.inf, 11.0)
        # 纯整数
        r_ip = milp(c=c, constraints=cons, integrality=np.array([1, 1]), bounds=Bounds([0, 0], [np.inf, np.inf]))
        print(f"scipy_milp_pureIP success={r_ip.success} status={r_ip.status} x={r_ip.x} profit={-r_ip.fun} gap={r_ip.mip_gap}")
        # MIP
        r_mip = milp(c=c, constraints=cons, integrality=np.array([0, 1]), bounds=Bounds([0, 0], [np.inf, np.inf]))
        print(f"scipy_milp_MIP success={r_mip.success} status={r_mip.status} x={r_mip.x} profit={-r_mip.fun} gap={r_mip.mip_gap}")
    else:
        print("SCIPY_SKIPPED_milp: enumeration is the primary solver.")

    print("\nDONE")


if __name__ == "__main__":
    main()
