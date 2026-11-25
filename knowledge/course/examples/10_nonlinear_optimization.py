#!/usr/bin/env python3
"""章节ID: 10_nonlinear_optimization
依赖: 标准库 + numpy（可选 scipy.optimize.minimize）
运行: python3 examples/10_nonlinear_optimization.py
【合成示例】教学函数，非实测。
"""

from __future__ import annotations

import sys

import numpy as np

TOL = 1e-10


def try_minimize():
    try:
        from scipy.optimize import minimize

        return minimize
    except ImportError:
        return None


def f_nonconv(x: float) -> float:
    """f(x)=(x^2-1)^2 + 0.1 x, 定义域 R。"""
    return (x * x - 1.0) ** 2 + 0.1 * x


def fp_nonconv(x: float) -> float:
    return 4.0 * x**3 - 4.0 * x + 0.1


def fpp_nonconv(x: float) -> float:
    return 12.0 * x**2 - 4.0


def newton_1d(x0: float, maxit: int = 30, tol: float = TOL):
    x = float(x0)
    hist = [x]
    status = "maxiter"
    for _ in range(maxit):
        g, h = fp_nonconv(x), fpp_nonconv(x)
        if abs(h) < 1e-14:
            status = "vanishing_hessian"
            break
        x_new = x - g / h
        hist.append(x_new)
        if abs(x_new - x) < tol and abs(fp_nonconv(x_new)) < tol:
            x = x_new
            status = "converged"
            break
        x = x_new
    return {"x": x, "f": f_nonconv(x), "grad": fp_nonconv(x), "hess": fpp_nonconv(x), "status": status, "x0": x0, "path": hist}


def f_conv(xy):
    x, y = xy
    return (x - 1.0) ** 2 + (y - 2.0) ** 2


def main() -> None:
    print("CHAPTER=10_nonlinear_optimization")
    print("SYNTHETIC=1")
    print(f"python={sys.version.split()[0]}")
    print(f"numpy={np.__version__}")
    minimize = try_minimize()
    print(f"scipy_minimize_available={minimize is not None}")

    # --- 凸问题：可证明全局 ---
    print("\n=== convex_quadratic (provably global) ===")
    # min (x-1)^2+(y-2)^2, Hessian = 2 I, 正定，严格凸，唯一全局极小 (1,2), f=0
    hess = np.array([[2.0, 0.0], [0.0, 2.0]])
    eigs = np.linalg.eigvalsh(hess)
    print(f"hessian=2I eigenvalues={eigs.tolist()} positive_definite={bool(np.all(eigs > 0))}")
    x_star = np.array([1.0, 2.0])
    print(f"closed_form_global_minimizer={x_star.tolist()} f={f_conv(x_star):.12g}")
    print("claim: unique global minimizer proved by strict convexity (Hessian PD), not by multi-start")

    if minimize is not None:
        for x0 in ([0.0, 0.0], [5.0, -3.0], [-10.0, 8.0]):
            r = minimize(f_conv, x0, method="BFGS", tol=1e-12)
            print(f"scipy_BFGS x0={x0} success={r.success} status={r.status} x={r.x} f={r.fun} nfev={r.nfev}")

    # --- 非凸一维：局部 vs 全局 ---
    print("\n=== nonconvex_1d f=(x^2-1)^2+0.1x ===")
    # 全部驻点：解 4x^3-4x+0.1=0
    roots = np.roots([4.0, 0.0, -4.0, 0.1])
    real_roots = sorted(r.real for r in roots if abs(r.imag) < 1e-10)
    print(f"cubic_all_roots={roots}")
    print(f"real_critical_points={real_roots}")
    crit = []
    for r in real_roots:
        typ = "local_min" if fpp_nonconv(r) > 0 else ("local_max" if fpp_nonconv(r) < 0 else "degenerate")
        crit.append((r, f_nonconv(r), typ, fpp_nonconv(r)))
        print(f"  x={r:.12g} f={f_nonconv(r):.12g} f''={fpp_nonconv(r):.12g} type={typ}")
    mins = [t for t in crit if t[2] == "local_min"]
    mins_sorted = sorted(mins, key=lambda t: t[1])
    xg, fg = mins_sorted[0][0], mins_sorted[0][1]
    xl, fl = mins_sorted[1][0], mins_sorted[1][1]
    print(f"proved_global_min_by_enumerating_all_critical_points: x={xg:.12g} f={fg:.12g}")
    print(f"other_local_min: x={xl:.12g} f={fl:.12g}")
    print("NOTE: the global claim above uses a complete 1D critical-point list; multi-start alone is only empirical")

    # Newton from two starts (初值决定收敛到哪个局部极小)
    for x0 in (1.2, -1.2):
        out = newton_1d(x0)
        typ = "local_min" if out["hess"] > 0 else "other"
        is_global = abs(out["x"] - xg) < 1e-6
        print(
            f"newton x0={x0} status={out['status']} x={out['x']:.12g} f={out['f']:.12g} "
            f"grad={out['grad']:.3e} type={typ} matches_proved_global={is_global}"
        )

    if minimize is not None:
        for x0 in (1.2, -1.2, 0.0):
            r = minimize(lambda v: f_nonconv(float(v[0])), np.array([x0]), method="BFGS", tol=1e-12)
            print(
                f"scipy_BFGS_1d x0={x0} success={r.success} status={r.status} "
                f"x={float(r.x[0]):.12g} f={float(r.fun):.12g} nfev={r.nfev}"
            )
        # 多起点：只作为经验证据
        starts = np.linspace(-2, 2, 9)
        found = []
        for x0 in starts:
            r = minimize(lambda v: f_nonconv(float(v[0])), np.array([x0]), method="BFGS", tol=1e-12)
            found.append((x0, float(r.x[0]), float(r.fun), bool(r.success)))
        best = min(found, key=lambda t: t[2])
        print(f"multistart_9_empirical_best x0={best[0]} x={best[1]:.12g} f={best[2]:.12g}")
        print("multistart_claim: empirical only; not a proof of global optimality")
    else:
        print("SCIPY_SKIPPED: scipy not installed; Newton + np.roots used.")

    print("\nDONE")


if __name__ == "__main__":
    main()
