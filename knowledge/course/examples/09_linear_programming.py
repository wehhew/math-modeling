#!/usr/bin/env python3
"""章节ID: 09_linear_programming
依赖: 标准库 + numpy（可选 scipy.optimize.linprog）
运行: python3 examples/09_linear_programming.py
随机种子: 无（确定性枚举）
【合成示例】教学假设数据，非实测。
"""

from __future__ import annotations

import sys

import numpy as np

TOL = 1e-9


def try_scipy_linprog():
    try:
        from scipy.optimize import linprog

        return linprog
    except ImportError:
        return None


def is_feasible(x, y, cons, tol=TOL):
    return all(a * x + b * y <= rhs + tol for a, b, rhs in cons)


def vertices(cons, tol=TOL):
    """二维线性不等式的顶点：每两条直线求交，保留可行点。"""
    pts = []
    n = len(cons)
    for i in range(n):
        for j in range(i + 1, n):
            a1, b1, r1 = cons[i]
            a2, b2, r2 = cons[j]
            A = np.array([[a1, b1], [a2, b2]], dtype=float)
            det = np.linalg.det(A)
            if abs(det) < tol:
                continue
            x, y = np.linalg.solve(A, np.array([r1, r2], dtype=float))
            if is_feasible(x, y, cons, tol):
                pts.append((float(x), float(y)))
    # 去重
    uniq = []
    for p in pts:
        if not any(abs(p[0] - q[0]) < 1e-8 and abs(p[1] - q[1]) < 1e-8 for q in uniq):
            uniq.append(p)
    return uniq


def report_status(name, cons, c, maximize=True, bounds_note=""):
    pts = vertices(cons)
    sense = 1 if maximize else -1
    print(f"\n=== {name} ===")
    if bounds_note:
        print(bounds_note)
    print("feasible_vertices:", [(round(x, 10), round(y, 10)) for x, y in pts])
    if not pts:
        # 可能不可行，也可能可行但无界且无顶点（如整条直线）
        print("vertex_status: no_corner_point (infeasible, or feasible without a vertex)")
        return {"status": "no_corner", "points": []}
    vals = [(x, y, c[0] * x + c[1] * y) for x, y in pts]
    vals.sort(key=lambda t: sense * t[2], reverse=True)
    for x, y, z in vals:
        print(f"  vertex ({x:.10g}, {y:.10g})  objective={z:.10g}")
    best = vals[0]
    # 粗略无界检测：沿可行方向探测
    unbounded = False
    # 从最佳顶点沿坐标轴与对角试探
    x0, y0, z0 = best
    for dx, dy in [(1, 0), (0, 1), (1, 1), (10, 1), (1, 10), (-1, 1), (1, -1)]:
        improved = True
        x, y = x0, y0
        for _ in range(8):
            x, y = x + dx, y + dy
            if not is_feasible(x, y, cons, tol=1e-7):
                improved = False
                break
            z = c[0] * x + c[1] * y
            if sense * z <= sense * z0 + 1e-8:
                improved = False
                break
        if improved:
            unbounded = True
            print(f"unbounded_ray_detected from ({x0}, {y0}) direction ({dx}, {dy})")
            break
    if unbounded:
        print("solve_status: unbounded")
        return {"status": "unbounded", "points": vals}
    print(f"solve_status: optimal  x*={best[0]:.10g} y*={best[1]:.10g} z*={best[2]:.10g}")
    return {"status": "optimal", "best": best, "points": vals}


def main() -> None:
    print("CHAPTER=09_linear_programming")
    print("SYNTHETIC=1")
    print(f"python={sys.version.split()[0]}")
    print(f"numpy={np.__version__}")
    linprog = try_scipy_linprog()
    print(f"scipy_linprog_available={linprog is not None}")

    # 【合成示例】工坊生产两种饮料（连续产量，件）
    # max z = 40 x + 30 y   （利润，元）
    # x + 2y <= 8   （工时，小时）
    # 2x + y <= 10  （原料，千克）
    # x, y >= 0
    cons_main = [
        (1.0, 2.0, 8.0),
        (2.0, 1.0, 10.0),
        (-1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
    ]
    c_main = (40.0, 30.0)
    res = report_status("synthetic_workshop_LP", cons_main, c_main, maximize=True)

    # 可行性复核
    if res["status"] == "optimal":
        x, y, z = res["best"]
        slack_labor = 8 - (x + 2 * y)
        slack_mat = 10 - (2 * x + y)
        print(f"feasibility slacks: labor={slack_labor:.12g} kg_hours, material={slack_mat:.12g} kg")
        print(f"nonnegativity: x={x:.12g} y={y:.12g}")
        assert slack_labor >= -TOL and slack_mat >= -TOL and x >= -TOL and y >= -TOL
        assert abs(z - (40 * x + 30 * y)) <= 1e-10

        # 影子价格：同一基（两资源约束保持紧）下的右端扰动
        # 对偶：min 8u+10v  s.t. u+2v>=40, 2u+v>=30, u,v>=0
        A = np.array([[1.0, 2.0], [2.0, 1.0]])
        u_v = np.linalg.solve(A.T, np.array([40.0, 30.0]))
        print(f"shadow_prices_dual: labor_u={u_v[0]:.12g} yuan/hour, material_v={u_v[1]:.12g} yuan/kg")
        eps = 1e-4
        # 工时 +eps
        cons_l = [(1.0, 2.0, 8.0 + eps), (2.0, 1.0, 10.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)]
        z_l = report_status("perturb_labor_+1e-4", cons_l, c_main)["best"][2]
        # 原料 +eps
        cons_m = [(1.0, 2.0, 8.0), (2.0, 1.0, 10.0 + eps), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)]
        z_m = report_status("perturb_material_+1e-4", cons_m, c_main)["best"][2]
        num_u = (z_l - z) / eps
        num_v = (z_m - z) / eps
        print(f"shadow_prices_finite_diff: labor={num_u:.12g} material={num_v:.12g}")
        print(f"shadow_price_match_labor={abs(num_u - u_v[0]) < 1e-6}")
        print(f"shadow_price_match_material={abs(num_v - u_v[1]) < 1e-6}")
        print("shadow_price_note: valid only while the same two constraints stay tight; not a market price")

    # 不可行
    cons_inf = [
        (1.0, 1.0, 1.0),    # x+y <= 1
        (-1.0, -1.0, -3.0),  # x+y >= 3  <=> -x-y <= -3
        (-1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
    ]
    report_status("infeasible_LP", cons_inf, (1.0, 1.0))

    # 无界: max x+y  s.t. x-y <= 1, x,y>=0
    cons_ub = [
        (1.0, -1.0, 1.0),
        (-1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
    ]
    report_status("unbounded_LP", cons_ub, (1.0, 1.0))

    if linprog is not None:
        print("\n=== scipy.optimize.linprog (minimize) ===")
        # 主问题：min -40x-30y
        r = linprog(
            c=[-40.0, -30.0],
            A_ub=[[1.0, 2.0], [2.0, 1.0]],
            b_ub=[8.0, 10.0],
            bounds=[(0, None), (0, None)],
            method="highs",
        )
        print(f"scipy_main success={r.success} status={r.status} message={r.message}")
        print(f"scipy_main x={r.x} fun={r.fun}  (fun is -profit)")
        profit = -float(r.fun) if r.fun is not None else None
        print(f"scipy_main_profit={profit}")
        if hasattr(r, "ineqlin"):
            print(f"scipy_marginals={r.ineqlin.marginals}")
            print(f"scipy_residuals={r.ineqlin.residual}")
        # 对照顶点最优
        if res["status"] == "optimal":
            ok = np.allclose(r.x, [res["best"][0], res["best"][1]], atol=1e-8)
            print(f"scipy_matches_vertices={ok}")

        r_inf = linprog(c=[-1.0, -1.0], A_ub=[[1.0, 1.0], [-1.0, -1.0]], b_ub=[1.0, -3.0], bounds=[(0, None), (0, None)], method="highs")
        print(f"scipy_infeasible success={r_inf.success} status={r_inf.status} message={r_inf.message}")
        r_ub = linprog(c=[-1.0, -1.0], A_ub=[[1.0, -1.0]], b_ub=[1.0], bounds=[(0, None), (0, None)], method="highs")
        print(f"scipy_unbounded success={r_ub.success} status={r_ub.status} message={r_ub.message}")
    else:
        print("\nSCIPY_SKIPPED: scipy not installed; vertex enumeration is the primary solver.")

    print("\nDONE")


if __name__ == "__main__":
    main()
