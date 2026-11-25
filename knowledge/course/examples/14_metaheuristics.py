#!/usr/bin/env python3
"""章节ID: 14_metaheuristics
依赖: 标准库 + numpy
运行: python3 examples/14_metaheuristics.py
随机种子: 42（所有随机方法共用，须写入 evidence）
【合成示例】教学函数，非实测。
"""

from __future__ import annotations

import sys

import numpy as np

SEED = 42
BOUNDS = (-2.0, 2.0)
BUDGET = 200  # 目标函数评价次数上限（三种方法各自独立计数）


def f(x: float) -> float:
    """与第10章相同的非凸一维函数，便于对照精确驻点。"""
    return (x * x - 1.0) ** 2 + 0.1 * x


def clip(x: float) -> float:
    return float(min(max(x, BOUNDS[0]), BOUNDS[1]))


def exact_baseline():
    roots = np.roots([4.0, 0.0, -4.0, 0.1])
    real = [r.real for r in roots if abs(r.imag) < 1e-10]
    mins = []
    for x in real:
        fpp = 12.0 * x**2 - 4.0
        if fpp > 0:
            mins.append((x, f(x)))
    mins.sort(key=lambda t: t[1])
    # 网格基线
    xs = np.linspace(BOUNDS[0], BOUNDS[1], 4001)
    fs = np.array([f(x) for x in xs])
    i = int(np.argmin(fs))
    return {"critical_mins": mins, "global_x": mins[0][0], "global_f": mins[0][1], "grid_x": float(xs[i]), "grid_f": float(fs[i]), "grid_n": 4001}


def simulated_annealing(rng: np.random.Generator, budget=BUDGET):
    # Luke §2.4：若新点更差，仍以 exp(-(fR-fS)/t) 接受（此处为最小化）
    x = clip(float(rng.uniform(*BOUNDS)))
    fx = f(x)
    nfev = 1
    best_x, best_f = x, fx
    t0, tmin, cool = 1.0, 1e-3, 0.95
    t = t0
    step = 0.4
    while nfev < budget:
        cand = clip(x + float(rng.normal(0.0, step)))
        fc = f(cand)
        nfev += 1
        d = fc - fx
        if d <= 0.0 or rng.random() < np.exp(-d / max(t, 1e-15)):
            x, fx = cand, fc
        if fx < best_f:
            best_x, best_f = x, fx
        t = max(t * cool, tmin)
    return {"method": "SA", "x": best_x, "f": best_f, "nfev": nfev, "t0": t0, "cool": cool, "step": step}


def genetic_algorithm(rng: np.random.Generator, budget=BUDGET):
    # 实数编码 GA：锦标赛选择、算术交叉、高斯变异（机制对照，非二进制经典编码的逐位实现）
    popsize = 20
    pop = rng.uniform(BOUNDS[0], BOUNDS[1], size=popsize)
    fit = np.array([f(x) for x in pop])
    nfev = popsize
    best_i = int(np.argmin(fit))
    best_x, best_f = float(pop[best_i]), float(fit[best_i])
    p_cx, p_mut, mut_sigma = 0.8, 0.3, 0.15

    def tournament():
        i, j = rng.integers(0, popsize, size=2)
        return int(i if fit[i] <= fit[j] else j)

    while nfev < budget:
        children = []
        while len(children) < popsize:
            pa, pb = pop[tournament()], pop[tournament()]
            if rng.random() < p_cx:
                a = float(rng.random())
                ca, cb = a * pa + (1 - a) * pb, a * pb + (1 - a) * pa
            else:
                ca, cb = float(pa), float(pb)
            if rng.random() < p_mut:
                ca = ca + float(rng.normal(0.0, mut_sigma))
            if rng.random() < p_mut:
                cb = cb + float(rng.normal(0.0, mut_sigma))
            children.extend([clip(ca), clip(cb)])
        children = np.array(children[:popsize])
        cfit = []
        for x in children:
            if nfev >= budget:
                break
            cfit.append(f(x))
            nfev += 1
        cfit = np.array(cfit)
        children = children[: len(cfit)]
        # 精英：保留上一代最好的 1 个
        elite_x, elite_f = best_x, best_f
        pop = children.copy()
        fit = cfit.copy()
        # 若本代未满（预算耗尽）则跳出
        if len(fit) == 0:
            break
        # 塞回精英
        worst = int(np.argmax(fit)) if len(fit) == popsize else None
        if worst is not None and elite_f <= fit[worst]:
            pop[worst] = elite_x
            fit[worst] = elite_f
        i = int(np.argmin(fit))
        if fit[i] < best_f:
            best_x, best_f = float(pop[i]), float(fit[i])
    return {"method": "GA", "x": best_x, "f": best_f, "nfev": nfev, "popsize": popsize, "p_cx": p_cx, "p_mut": p_mut, "mut_sigma": mut_sigma}


def particle_swarm(rng: np.random.Generator, budget=BUDGET):
    # 采用常见的惯性+个体最优+全局最优形式（全体为 informant 的简化；对照 Luke Algorithm 39）
    n = 20
    pos = rng.uniform(BOUNDS[0], BOUNDS[1], size=n)
    vel = 0.5 * (rng.uniform(*BOUNDS, size=n) - rng.uniform(*BOUNDS, size=n))
    fit = np.array([f(x) for x in pos])
    nfev = n
    pbest = pos.copy()
    pfit = fit.copy()
    g = int(np.argmin(pfit))
    gbest, gfit = float(pbest[g]), float(pfit[g])
    alpha, beta, delta, eps = 0.7, 1.4, 1.4, 1.0  # Luke: α 惯性, β 个体, δ 全局；ϵ=1
    while nfev < budget:
        for i in range(n):
            if nfev >= budget:
                break
            r1, r2 = float(rng.random()), float(rng.random())
            vel[i] = (
                alpha * vel[i]
                + r1 * beta * (pbest[i] - pos[i])
                + r2 * delta * (gbest - pos[i])
            )
            pos[i] = clip(pos[i] + eps * vel[i])
            fi = f(pos[i])
            nfev += 1
            if fi < pfit[i]:
                pfit[i], pbest[i] = fi, pos[i]
                if fi < gfit:
                    gfit, gbest = fi, float(pos[i])
    return {"method": "PSO", "x": gbest, "f": gfit, "nfev": nfev, "n_particles": n, "alpha": alpha, "beta": beta, "delta": delta}


def main() -> None:
    print("CHAPTER=14_metaheuristics")
    print("SYNTHETIC=1")
    print(f"python={sys.version.split()[0]}")
    print(f"numpy={np.__version__}")
    print(f"SEED={SEED}")
    print(f"BOUNDS={BOUNDS}")
    print(f"BUDGET_per_method={BUDGET}")

    base = exact_baseline()
    print("\n=== exact / grid baseline (not a metaheuristic) ===")
    print(f"critical_local_mins={[(float(x), float(fx)) for x, fx in base['critical_mins']]}")
    print(f"proved_global_from_all_critical_points x={base['global_x']:.12g} f={base['global_f']:.12g}")
    print(f"grid_n={base['grid_n']} grid_x={base['grid_x']:.12g} grid_f={base['grid_f']:.12g}")

    rng = np.random.default_rng(SEED)
    sa = simulated_annealing(rng)
    ga = genetic_algorithm(rng)
    pso = particle_swarm(rng)

    print("\n=== metaheuristics with fixed seed and budget (empirical only) ===")
    for r in (sa, ga, pso):
        err = abs(r["f"] - base["global_f"])
        near = err < 1e-3
        print(
            f"{r['method']}: x={r['x']:.12g} f={r['f']:.12g} nfev={r['nfev']} "
            f"abs_f_err_vs_proved_global={err:.3e} near_global={near}"
        )
        extra = {k: v for k, v in r.items() if k not in {"method", "x", "f", "nfev"}}
        print(f"  params={extra}")

    print("NO_GLOBAL_GUARANTEE: stochastic heuristics do not prove global optimality")
    print("even if this run lands near the known 1D global min; another seed/budget may miss it.")
    print("comparison: the exact critical-point list and a 4001-point grid are the verifiable baselines.")

    # 再用一个“较差预算/不同种子”展示可能错过（仍固定种子，可复现）
    rng_b = np.random.default_rng(0)
    sa_small = simulated_annealing(rng_b, budget=15)
    print(
        f"SA_budget15_seed0: x={sa_small['x']:.12g} f={sa_small['f']:.12g} "
        f"err={abs(sa_small['f']-base['global_f']):.3e} (may miss; still reproducible)"
    )
    print("\nDONE")


if __name__ == "__main__":
    main()
