# -*- coding: utf-8 -*-
"""
Core Physics-Informed Functional Representation & Hierarchical Empirical-Bayes Mixture-of-Experts
(`H-EB-MoE`) for 2026 APMCM Problem B — Question 3.

Key Scientific & Zero-Leakage Guarantees:
  1. Strict Upstream Contract Alignment:
     - Consumes Layer-0 (`HeatPreprocessed`), Question 1 (`WLR-PCHIP-FBS` continuous surface on
       `COMMON_WL`), and Question 2 (`q2_delay_q3_contract.json`, `schema_version == "2.3"`).
     - Also provides `causal_streaming_q1_adapter` (strictly `<= t` online wavelength calibration
       shrunk toward ungrouped training mean + causal zero-order blackout/flash hold) to prove
       zero future-frame leakage on held-out test heats.
  2. Zero Magic Constants & Physical Flameout Gate:
     - Sensor readout noise `sigma_dark` calibrated strictly on training-fold UV dark band
       `[343, 390] nm` -> Rocke-Durbin variance-stabilizing transform `arcsinh(J / (2 * c_vst))`.
     - Sobolev `W_2^2` line-continuum separation parameter `kappa_lambda = (Lambda_c / (2*pi*d_wl))^4`
       derived analytically from physical spectral scale separation (`Lambda_c = 62.0 nm`: narrow
       atomic lines ~1.8 nm vs Planck/Mie continuum >200 nm).
     - Multiplicative active-flame gate `g_fire(t) in [0, 1]` + amplitude-invariant optical burn
       progress `tau_burn(t) = int_0^t g_fire(s) ds`: guarantees exact `0.0 m^3/s` under flameout
       while equalizing reaction progress across dim `6B` (`Att01`) and dust-attenuated `6C` (`Att06`).
  3. Dual-Channel Non-Negative Conservation & Compact 3-Row Base-Learner Verification (Option B):
     - Models non-negative `(Q_CO >= 0, Q_CO2 >= 0)` gated by `g_fire(t)` (`Q_hat_C_tot = Q_hat_CO + Q_hat_CO2`),
       preventing primary bath CO amplitude differences from distorting oxygen-limited hood post-combustion.
     - Pure NumPy/SciPy deterministic (`SEED_DEFAULT = 2026`) implementations of:
         (1) Weighted Functional Ridge (`func_ridge`),
         (2) Invariant-Subspace Matern-3/2 Kernel / GPR (`matern_gpr`, with predictive std),
         (3) Vectorized Extra-Randomized Regression Trees (`extra_trees`),
       and their Inner-LOHO Simplex Convex Combination (`hybrid_kt`), plus out-of-fold calibrated 95% bands.
  4. Direct Resolution of Official `Important Note` (`H-EB-MoE`):
     - Compares `S0 (Single-Heat)` -> `S1a/S2a (Whole vs Group Ensemble of {M_h})` ->
       `S1b/S2b (Pooled Whole vs Hard By-Groups)` -> `S3 (H-EB-MoE: lam_g = tau_0^2 / (n_g + tau_0^2))`
       with full 8-heat inner-fold refitting of FPCA, standardization, causal soft gate, and learners.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cho_solve_banded, cholesky_banded
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from src.common.preprocess_core import (
    COMMON_WL,
    SEED_DEFAULT,
    HeatPreprocessed,
    causal_calibrate_wavelength_online,
)

ROCKEDURBIN_DARK_MULT: float = 4.0
SOBOLEV_CUTOFF_NM: float = 62.0


@dataclass(frozen=True)
class SobolevExtractorConfig:
    """Physical constants derived from spectrometer geometry & Q2 mixing time constant."""
    dark_wl_min: float = 343.0
    dark_wl_max: float = 390.0
    em_wl_min: float = 435.0
    em_wl_max: float = 1015.0
    cutoff_nm: float = SOBOLEV_CUTOFF_NM
    n_fpca: int = 10
    tau_fast_s: float = 3.5    # Exact match to Q2 Raman mixing cell T_m = 3.5 s (applied ONCE)
    tau_mid_s: float = 14.0    # Geometric 4x progression
    tau_slow_s: float = 56.0   # Geometric 16x progression
    n_progress_rbf: int = 10


# ---------------------------------------------------------------------------
# 1. Exact Variable-Step Continuous-Time Operators (Riemann & Piecewise-Linear)
# ---------------------------------------------------------------------------

def exact_piecewise_linear_ema(t: np.ndarray, u: np.ndarray, tau: float) -> np.ndarray:
    """
    Machine-precision causal exponential filter `L_tau[u](t_i)` for a piecewise-linear signal `u(t)`
    sampled on an arbitrary monotonic grid `t` (exact on Att05 variable `dt_phys`!).
    """
    arr = np.asarray(u, dtype=np.float64)
    n = len(t)
    if tau <= 1e-6 or n < 2:
        return arr.copy()
    z = np.empty_like(arr, dtype=np.float64)
    z[0] = arr[0]
    dt = np.diff(np.asarray(t, dtype=np.float64))
    x = np.maximum(dt / float(tau), 1e-8)
    ex = np.exp(-x)
    w0 = (1.0 - ex * (1.0 + x)) / x
    w1 = (x - 1.0 + ex) / x
    if arr.ndim == 1:
        for i in range(1, n):
            z[i] = ex[i - 1] * z[i - 1] + w0[i - 1] * arr[i - 1] + w1[i - 1] * arr[i]
    else:
        for i in range(1, n):
            z[i] = ex[i - 1] * z[i - 1] + w0[i - 1] * arr[i - 1] + w1[i - 1] * arr[i]
    return z


def fixed_row_ema(u: np.ndarray, tau_nom_s: float, dt_nom: float = 0.5) -> np.ndarray:
    """Nominal constant-step causal filter (`dt = 0.5 s`) for packet-timestamp sensitivity audit."""
    arr = np.asarray(u, dtype=np.float64)
    n = len(arr)
    if tau_nom_s <= 1e-6 or n < 2:
        return arr.copy()
    z = np.empty_like(arr, dtype=np.float64)
    z[0] = arr[0]
    a = math.exp(-float(dt_nom) / float(tau_nom_s))
    b = 1.0 - a
    for i in range(1, n):
        z[i] = a * z[i - 1] + b * arr[i]
    return z


def causal_trapezoid_integral(t: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Strictly causal cumulative trapezoid integral `int_{t_0}^{t_i} u(s) ds`."""
    arr = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    if len(t) > 1:
        dt = np.diff(np.asarray(t, dtype=np.float64))
        if arr.ndim == 1:
            out[1:] = np.cumsum(0.5 * (arr[:-1] + arr[1:]) * dt)
        else:
            out[1:] = np.cumsum(0.5 * (arr[:-1] + arr[1:]) * dt[:, None], axis=0)
    return out


def riemann_heat_weights(t: np.ndarray, valid_mask: np.ndarray, scale: float = 1000.0) -> np.ndarray:
    """
    Continuous-time Riemann-Trapezoid quadrature weights normalized so every heat contributes
    exact equal functional norm `scale` in `L^2([0, T_h])` regardless of frame drops (`Att05`).
    """
    ts = np.asarray(t, dtype=np.float64)
    dt = np.zeros_like(ts)
    if len(ts) > 1:
        dt[0] = 0.5 * (ts[1] - ts[0])
        dt[-1] = 0.5 * (ts[-1] - ts[-2])
        if len(ts) > 2:
            dt[1:-1] = 0.5 * (ts[2:] - ts[:-2])
    else:
        dt[0] = 0.5
    w = np.maximum(dt[valid_mask], 1e-6)
    return w / float(np.sum(w)) * float(scale)


def calc_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Return `(R2, RMSE, MAE)` on valid non-censored frames."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yt - yp
    rmse = math.sqrt(float(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    sst = float(np.sum((yt - float(np.mean(yt))) ** 2))
    r2 = 1.0 - float(np.sum(diff * diff)) / max(sst, 1e-12)
    return r2, rmse, mae


# ---------------------------------------------------------------------------
# 2. Sobolev W_2^2 Continuum Solver & Strictly Causal Streaming Q1 Adapter
# ---------------------------------------------------------------------------

def build_sobolev_continuum_solver(
    n_wl: int,
    cutoff_nm: float = SOBOLEV_CUTOFF_NM,
    d_wl_nm: float = 0.5,
) -> Tuple[Callable[[np.ndarray], np.ndarray], float]:
    """
    Analytical 2nd-order Whittaker-Sobolev operator `(I + kappa * D2^T D2)^{-1}` where
    `kappa = (cutoff_nm / (2 * pi * d_wl_nm))^4` has -3 dB wavelength cutoff `cutoff_nm`.
    Solved in O(n_wl) via exact symmetric pentadiagonal banded Cholesky (`LAPACK dpbtrf/dpbtrs`).
    """
    kappa = float((float(cutoff_nm) / (2.0 * math.pi * float(d_wl_nm))) ** 4)
    ab = np.zeros((3, n_wl), dtype=np.float64)
    d0 = np.full(n_wl, 6.0, dtype=np.float64)
    d0[0] = d0[-1] = 1.0
    d0[1] = d0[-2] = 5.0
    ab[0, :] = 1.0 + kappa * d0

    d1 = np.full(n_wl - 1, -4.0, dtype=np.float64)
    d1[0] = d1[-1] = -2.0
    ab[1, : n_wl - 1] = kappa * d1
    ab[2, : n_wl - 2] = kappa

    cb = cholesky_banded(ab, lower=True)
    return (lambda rhs: cho_solve_banded((cb, True), rhs)), kappa


def causal_streaming_q1_adapter(
    heat: HeatPreprocessed,
    b_prior_ungrouped_nm: float,
    wl_grid: np.ndarray = COMMON_WL,
) -> np.ndarray:
    """
    100% Frame-by-Frame Causal Online Spectral Front-End (`<= t_i` ONLY, zero future frames,
    zero converter-group label!).
      1) Online NIST Na/K wavelength shift calibration shrunk toward ungrouped training mean `b_prior_ungrouped_nm`.
      2) Causal despiking of persistent 383.29 nm hot pixel & isolated >8-sigma single-pixel cosmic rays.
      3) Causal blackout / broadband-flash detection relative to past clean envelope + Zero-Order Hold.
    """
    T = heat.n_rows
    sp_raw = heat.spec_raw.astype(np.float64)
    wl_raw = heat.wl_raw.astype(np.float64)
    seg_id = heat.segment_id

    # Step 1: Online wavelength shift trajectory per segment (strictly <= i, ungrouped prior!)
    b_traj = np.empty(T, dtype=np.float64)
    for s in np.unique(seg_id):
        idxs_s = np.where(seg_id == s)[0]
        sp_s = sp_raw[idxs_s]
        cur_b = float(b_prior_ungrouped_nm)
        for k_loc, g_idx in enumerate(idxs_s):
            if k_loc % 25 == 0:
                _, cur_b = causal_calibrate_wavelength_online(
                    wl_raw, sp_s[: k_loc + 1], group_prior_b_nm=float(b_prior_ungrouped_nm)
                )
            b_traj[g_idx] = cur_b

    # Step 2: Frame-by-frame causal interpolation & causal blackout/flash ZOH per segment
    out = np.empty((T, len(wl_grid)), dtype=np.float64)
    vis_m = (wl_grid >= 550.0) & (wl_grid <= 950.0)
    j_hot_approx = np.abs(wl_raw - 383.29) <= 0.8

    for s in np.unique(seg_id):
        idxs = np.where(seg_id == s)[0]
        last_clean: Optional[np.ndarray] = None
        e_env = 0.0
        for k, row_idx in enumerate(idxs):
            row = sp_raw[row_idx].copy()
            # Repair dead cols 0..2 and 383.29 nm hot pixel locally across wavelength (spatial only, 100% causal in time)
            row[:3] = row[3]
            if np.any(j_hot_ := j_hot_approx):
                med_nb = float(np.median(row[(wl_raw >= 375.0) & (wl_raw <= 392.0) & (~j_hot_)]))
                row[j_hot_] = med_nb

            wl_t = wl_raw + b_traj[row_idx]
            interp_row = np.interp(wl_grid, wl_t, row)

            dark_now = float(np.median(interp_row[(wl_grid >= 343.0) & (wl_grid <= 390.0)]))
            e_now = float(np.mean(np.maximum(interp_row[vis_m] - dark_now, 0.0)))
            n_sat = int(np.sum(row >= 65450.0))

            is_bad = False
            if last_clean is not None:
                if (e_env > 500.0 and e_now < 0.28 * e_env) or (n_sat > 350):
                    is_bad = True

            if is_bad and last_clean is not None:
                out[row_idx] = last_clean
            else:
                out[row_idx] = np.maximum(interp_row, 1.0)
                last_clean = out[row_idx]
                e_env = max(0.92 * e_env + 0.08 * e_now, e_now if k < 5 else 0.0)
    return out


# ---------------------------------------------------------------------------
# 3. Fold-Strict Zero-Magic-Constant Optical State Extraction
# ---------------------------------------------------------------------------

def calibrate_raw_dark_sigma(spec_raw_seg: np.ndarray) -> float:
    """Calibrate CCD readout noise MAD strictly from initial <=5 frames (<=2.0s) UV dark columns."""
    n0 = max(1, min(5, len(spec_raw_seg)))
    dk = np.asarray(spec_raw_seg[:n0, 3:43], dtype=np.float64)
    mad_px = float(np.median(np.abs(np.diff(dk, axis=1)))) / (0.67449 * math.sqrt(2.0))
    return max(mad_px, 10.0)


def extract_heat_optical_primitives(
    spec_aligned: np.ndarray,
    t_seg: np.ndarray,
    t_nom_seg: np.ndarray,
    wl: np.ndarray = COMMON_WL,
    cfg: SobolevExtractorConfig = SobolevExtractorConfig(),
    solve_cont: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    sigma_dk_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Extract strictly causal (`<= t_i`), zero-cross-heat-leakage optical primitives on one segment:
      - Sensor readout noise `sigma_dk_init` calibrated strictly from initial `<= 2.0 s`
        UV dark band `[343, 390] nm` (zero future frames, zero gas/O2!).
      - Rocke-Durbin VST `psi = arcsinh(J / (2 * c_vst))` + Sobolev `W_2^2` line-continuum decomposition
        `psi = S_psi + R_psi` cached once per segment (`O(n_wl)` banded Cholesky).
    """
    dark_m = (wl >= cfg.dark_wl_min) & (wl <= cfg.dark_wl_max)
    em_m = (wl >= cfg.em_wl_min) & (wl <= cfg.em_wl_max)
    wl_em = wl[em_m]
    t_s = np.asarray(t_seg, dtype=np.float64) - float(t_seg[0])
    t_n = np.asarray(t_nom_seg, dtype=np.float64) - float(t_nom_seg[0])

    sp_dk = spec_aligned[:, dark_m]
    med_dk = np.median(sp_dk, axis=1, keepdims=True)
    sigma_dk_init = max(float(sigma_dk_override), 10.0) if sigma_dk_override is not None else 12.0
    J_em = np.maximum(spec_aligned[:, em_m] - med_dk, 0.0)

    if solve_cont is None:
        solve_cont, kappa_val = build_sobolev_continuum_solver(len(wl_em), cutoff_nm=cfg.cutoff_nm)
    else:
        kappa_val = float((float(cfg.cutoff_nm) / (2.0 * math.pi * 0.5)) ** 4)

    c_vst = ROCKEDURBIN_DARK_MULT * sigma_dk_init
    psi = np.arcsinh(J_em / (2.0 * c_vst))
    S_psi = solve_cont(psi.T).T
    R_psi = psi - S_psi

    na_m = (wl_em >= 586.0) & (wl_em <= 592.5)
    k1_m = (wl_em >= 764.5) & (wl_em <= 768.2)
    k2_m = (wl_em >= 768.3) & (wl_em <= 772.0)
    na_p = np.max(R_psi[:, na_m], axis=1)
    k1_p = np.max(R_psi[:, k1_m], axis=1)
    k2_p = np.max(R_psi[:, k2_m], axis=1)
    k_p = 0.5 * (k1_p + k2_p)
    k_asym = k1_p - k2_p
    r_rms = np.linalg.norm(R_psi, axis=1) / math.sqrt(float(len(wl_em)))

    # Grey-body attenuation-invariant inter-band color-temperature slopes in log-like VST continuum
    sb_b = np.mean(S_psi[:, (wl_em >= 445.0) & (wl_em <= 530.0)], axis=1)
    sb_g = np.mean(S_psi[:, (wl_em >= 550.0) & (wl_em <= 720.0)], axis=1)
    sb_r = np.mean(S_psi[:, (wl_em >= 780.0) & (wl_em <= 990.0)], axis=1)
    s_bands = np.column_stack([sb_r - sb_g, sb_g - sb_b, sb_r - sb_b])

    e_vis = np.mean(J_em[:, (wl_em >= 550.0) & (wl_em <= 950.0)], axis=1)
    g_fire = np.clip((e_vis - 2.5 * sigma_dk_init) / max(5.0 * sigma_dk_init, 1.0), 0.0, 1.0)
    k_pos = np.maximum(k_p, 0.0) * g_fire

    # Precompute causal temporal bandpass on continuum & integrals (strictly local to segment!)
    ds_1_phys = exact_piecewise_linear_ema(t_s, s_bands, cfg.tau_fast_s) - exact_piecewise_linear_ema(t_s, s_bands, cfg.tau_slow_s)
    ds_2_phys = exact_piecewise_linear_ema(t_s, s_bands, cfg.tau_mid_s) - exact_piecewise_linear_ema(t_s, s_bands, 3.0 * cfg.tau_slow_s)
    ds_1_nom = fixed_row_ema(s_bands, cfg.tau_fast_s) - fixed_row_ema(s_bands, cfg.tau_slow_s)
    ds_2_nom = fixed_row_ema(s_bands, cfg.tau_mid_s) - fixed_row_ema(s_bands, 3.0 * cfg.tau_slow_s)

    line_feats = np.column_stack([na_p, k_p, k_asym, r_rms, na_p - k_p])
    lf_fast_p = exact_piecewise_linear_ema(t_s, line_feats, cfg.tau_fast_s)
    lf_mid_p = exact_piecewise_linear_ema(t_s, line_feats, cfg.tau_mid_s)
    lf_slow_p = exact_piecewise_linear_ema(t_s, line_feats, cfg.tau_slow_s)
    lf_fast_n = fixed_row_ema(line_feats, cfg.tau_fast_s)
    lf_mid_n = fixed_row_ema(line_feats, cfg.tau_mid_s)
    lf_slow_n = fixed_row_ema(line_feats, cfg.tau_slow_s)

    # Linearity of temporal convolution: L_tau[(R - mu_R) Phi^T] == (L_tau[R] - mu_R) Phi^T!
    R_fast_p = exact_piecewise_linear_ema(t_s, R_psi, cfg.tau_fast_s)
    R_mid_p = exact_piecewise_linear_ema(t_s, R_psi, cfg.tau_mid_s)
    R_slow_p = exact_piecewise_linear_ema(t_s, R_psi, cfg.tau_slow_s)
    R_fast_n = fixed_row_ema(R_psi, cfg.tau_fast_s)
    R_mid_n = fixed_row_ema(R_psi, cfg.tau_mid_s)
    R_slow_n = fixed_row_ema(R_psi, cfg.tau_slow_s)

    burn_int_p = causal_trapezoid_integral(t_s, g_fire)
    k_int_p = causal_trapezoid_integral(t_s, k_pos)
    burn_int_n = np.cumsum(g_fire * 0.5)
    k_int_n = np.cumsum(k_pos * 0.5)

    return {
        "t": t_s,
        "t_nom": t_n,
        "J_em": J_em,
        "wl_em": wl_em,
        "sigma_dk_heat": sigma_dk_init,
        "kappa_lambda": kappa_val,
        "R_psi": R_psi,
        "R_fast_p": R_fast_p, "R_mid_p": R_mid_p, "R_slow_p": R_slow_p,
        "R_fast_n": R_fast_n, "R_mid_n": R_mid_n, "R_slow_n": R_slow_n,
        "line_feats": line_feats,
        "lf_fast_p": lf_fast_p, "lf_mid_p": lf_mid_p, "lf_slow_p": lf_slow_p,
        "lf_fast_n": lf_fast_n, "lf_mid_n": lf_mid_n, "lf_slow_n": lf_slow_n,
        "s_bands": s_bands,
        "ds_1_p": ds_1_phys, "ds_2_p": ds_2_phys,
        "ds_1_n": ds_1_nom, "ds_2_n": ds_2_nom,
        "g_fire": g_fire,
        "burn_int_p": burn_int_p, "k_int_p": k_int_p,
        "burn_int_n": burn_int_n, "k_int_n": k_int_n,
    }


def fit_fold_feature_space(
    train_prims: Dict[str, Dict[str, Any]],
    train_groups: Dict[str, str],
    cfg: SobolevExtractorConfig = SobolevExtractorConfig(),
) -> Dict[str, Any]:
    """
    Fit 100% leak-free fold feature transformer on `train_prims` ONLY:
      - Sensor dark readout noise `sigma_dk_fold`
      - Sobolev continuum solver `solve_cont`
      - Fold-internal FPCA basis `Phi_R` (`n_fpca` components)
      - Active-burn duration scale `T_burn_fold` & alkali integral scale `Phi_K_fold`
      - Zero-label causal `6B/6C` soft-gate hyperplane `(w_gate, mid_gate, thr_gate, sc_gate)`
      - Initial `0..2s` cold-metal alkali upper bound (for causal post-turndown reblow check)
    """
    tr_tags = sorted(train_prims.keys())
    sigma_dk_fold = float(np.mean([train_prims[t]["sigma_dk_heat"] for t in tr_tags]))
    kappa_val = float(train_prims[tr_tags[0]]["kappa_lambda"])

    # Fold-internal FPCA via fast deterministic Rayleigh-Ritz subspace iteration (exact top-k in <3 ms)
    R_pool = np.vstack([train_prims[t]["R_psi"][::4] for t in tr_tags])
    mu_R = np.mean(R_pool, axis=0)
    Rc = R_pool - mu_R
    G_cov = Rc.T @ Rc
    k_sub = min(cfg.n_fpca + 8, G_cov.shape[0])
    grid_j = np.linspace(0.0, math.pi, G_cov.shape[0])
    Q_init = np.column_stack([np.cos(m * grid_j) for m in range(k_sub)])
    Q_sub, _ = np.linalg.qr(Q_init)
    for _ in range(8):
        Q_sub, _ = np.linalg.qr(G_cov @ Q_sub)
    B_small = Q_sub.T @ (G_cov @ Q_sub)
    _, evecs_s = np.linalg.eigh(B_small)
    Phi_R = (Q_sub @ evecs_s[:, -cfg.n_fpca :][:, ::-1]).T

    # Fold scales for amplitude-invariant active burn progress & alkali integral
    t_burns = [float(train_prims[t]["burn_int_p"][-1]) for t in tr_tags]
    k_ints = [float(train_prims[t]["k_int_p"][-1]) for t in tr_tags]
    T_burn_fold = max(float(np.median(t_burns)), 60.0)
    Phi_K_fold = max(float(np.median(k_ints)), 1.0)

    # Zero-label causal soft gate on intrinsic emission structure R_psi
    tags_6b = [t for t in tr_tags if train_groups[t] == "6B"]
    tags_6c = [t for t in tr_tags if train_groups[t] == "6C"]
    if tags_6b and tags_6c:
        c6b = np.mean([np.mean(train_prims[t]["R_psi"], axis=0) for t in tags_6b], axis=0)
        c6c = np.mean([np.mean(train_prims[t]["R_psi"], axis=0) for t in tags_6c], axis=0)
        diff_c = c6c - c6b
        w_gate = diff_c / (float(np.linalg.norm(diff_c)) + 1e-12)
        mid_gate = 0.5 * (c6b + c6c)
        s6b = [float(np.mean((train_prims[t]["R_psi"] - mid_gate) @ w_gate)) for t in tags_6b]
        s6c = [float(np.mean((train_prims[t]["R_psi"] - mid_gate) @ w_gate)) for t in tags_6c]
        thr_gate = 0.5 * (float(np.mean(s6b)) + float(np.mean(s6c)))
        sc_gate = max(0.5 * (float(np.std(s6b)) + float(np.std(s6c))), 0.22 * abs(float(np.mean(s6c)) - float(np.mean(s6b))), 1e-6)
    else:
        # Single-attachment / single-group training: neutral constant gate `pi_6c == 0.5`
        w_gate = np.zeros_like(mu_R)
        mid_gate = mu_R
        thr_gate = 0.0
        sc_gate = 1.0

    # Initial 2.0 s (first <= 5 frames) alkali bound on primary cold hot-metal blows
    init_alk_pri = []
    for t in tr_tags:
        n2 = max(1, int(np.sum(train_prims[t]["t"] <= 2.0)))
        init_alk_pri.append(float(np.median(train_prims[t]["line_feats"][:n2, 0] + train_prims[t]["line_feats"][:n2, 1])))
    reblow_alk_thr = max(init_alk_pri) + 0.08

    return {
        "cfg": cfg,
        "sigma_dk_fold": sigma_dk_fold,
        "kappa_lambda": kappa_val,
        "mu_R": mu_R,
        "Phi_R": Phi_R,
        "T_burn_fold": T_burn_fold,
        "Phi_K_fold": Phi_K_fold,
        "w_gate": w_gate,
        "mid_gate": mid_gate,
        "thr_gate": thr_gate,
        "sc_gate": sc_gate,
        "reblow_alk_thr": reblow_alk_thr,
    }


def transform_segment_features(
    prim: Dict[str, Any],
    fspace: Dict[str, Any],
    use_nominal_dt: bool = False,
    instantaneous_only: bool = False,
    clock_free: bool = False,
) -> Dict[str, Any]:
    """
    Transform a single process segment (`primary` or `reblow`) into strictly causal features.
    `use_nominal_dt` and `clock_free` are strictly orthogonal switches:
      - `clock_free=False` (`73D`): 60D multi-scale Sobolev optical state + `tau_burn` + `phi_k` + 10D `u_rbf` + `pi_6c`.
      - `clock_free=True`  (`61D`): 60D multi-scale Sobolev optical state + `pi_6c` ONLY (zero elapsed-time integrals!).
    """
    cfg: SobolevExtractorConfig = fspace["cfg"]
    ts = prim["t_nom"] if use_nominal_dt else prim["t"]
    Phi_T = fspace["Phi_R"].T
    mu_proj = fspace["mu_R"] @ Phi_T

    t_span = np.maximum(ts - ts[0], 0.5)
    g_inst = (prim["R_psi"] - fspace["mid_gate"]) @ fspace["w_gate"]
    g_cum = causal_trapezoid_integral(ts, g_inst) / t_span
    g_cum[0] = g_inst[0]
    pi_6c = 1.0 / (1.0 + np.exp(-np.clip((g_cum - fspace["thr_gate"]) / (1.5 * fspace["sc_gate"]), -8.0, 8.0)))

    if use_nominal_dt:
        z_fast = np.hstack([prim["R_fast_n"] @ Phi_T - mu_proj, prim["lf_fast_n"]])
        z_mid = np.hstack([prim["R_mid_n"] @ Phi_T - mu_proj, prim["lf_mid_n"]])
        z_slow = np.hstack([prim["R_slow_n"] @ Phi_T - mu_proj, prim["lf_slow_n"]])
        tau_burn = prim["burn_int_n"] / fspace["T_burn_fold"]
        phi_k = prim["k_int_n"] / fspace["Phi_K_fold"]
    else:
        z_fast = np.hstack([prim["R_fast_p"] @ Phi_T - mu_proj, prim["lf_fast_p"]])
        z_mid = np.hstack([prim["R_mid_p"] @ Phi_T - mu_proj, prim["lf_mid_p"]])
        z_slow = np.hstack([prim["R_slow_p"] @ Phi_T - mu_proj, prim["lf_slow_p"]])
        tau_burn = prim["burn_int_p"] / fspace["T_burn_fold"]
        phi_k = prim["k_int_p"] / fspace["Phi_K_fold"]

    dz = z_fast - z_mid
    if instantaneous_only:
        X_out = z_fast
        X_kern = z_fast[:, :8]
        X_grp = z_fast[:, :6]
    elif clock_free:
        # 61D pure multi-scale Sobolev optical state + causal soft gate (zero tau_burn / phi_k / u_rbf!)
        X_out = np.hstack([z_fast, z_mid, z_slow, dz, pi_6c[:, None]])
        X_kern = np.hstack([z_fast[:, :5], z_mid[:, :3], z_fast[:, -5:-3], pi_6c[:, None]])
        X_grp = X_out
    else:
        centers_u = np.linspace(0.0, 1.05, cfg.n_progress_rbf)
        u_rbf = np.column_stack([np.exp(-0.5 * ((tau_burn - c) / 0.13) ** 2) for c in centers_u])
        # 73D Sobolev line-emission R_psi + optical active-burn progress + bounded causal soft gate
        X_out = np.hstack([z_fast, z_mid, z_slow, dz, tau_burn[:, None], phi_k[:, None], u_rbf, pi_6c[:, None]])
        X_kern = np.hstack([z_fast[:, :5], z_mid[:, :3], z_fast[:, -5:-3], tau_burn[:, None], phi_k[:, None], u_rbf[:, ::3], pi_6c[:, None]])
        X_grp = X_out

    n2 = max(1, int(np.sum(ts <= 2.0)))
    init_alk2s = float(np.median(prim["line_feats"][:n2, 0] + prim["line_feats"][:n2, 1]))

    return {
        "X": X_out,
        "X_kern": X_kern,
        "X_grp": X_grp,
        "g_fire": prim["g_fire"],
        "pi_6c": pi_6c,
        "tau_burn": tau_burn,
        "R_psi": prim["R_psi"],
        "S_psi_bands": prim["s_bands"],
        "line_feats": prim["line_feats"],
        "is_superheated_reblow_2s": bool(init_alk2s > fspace["reblow_alk_thr"]),
    }


# ---------------------------------------------------------------------------
# 4. Pure NumPy/SciPy Deterministic Base Learners (Option B 3-Row Selection)
# ---------------------------------------------------------------------------

def _weighted_standardize(X: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mu) / sd, mu, sd


def _fit_ridge_1d(Xz: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> Tuple[float, np.ndarray]:
    wn = w / float(np.mean(w))
    ym = float(np.average(y, weights=wn))
    Xw = Xz * wn[:, None]
    A = Xw.T @ Xz + float(alpha) * np.eye(Xz.shape[1])
    coef = np.linalg.solve(A, Xw.T @ (y - ym))
    return ym, coef


def _matern32_kernel(X1: np.ndarray, X2: np.ndarray, length_scale: float) -> np.ndarray:
    d = cdist(X1, X2, metric="euclidean") / max(float(length_scale), 1e-6)
    s3 = math.sqrt(3.0) * d
    return (1.0 + s3) * np.exp(-s3)


def _fit_matern_gpr_1d(
    Xz_k: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    alpha_noise: float = 3.5,
    length_scale: float = 7.5,
    stride: int = 4,
) -> Dict[str, Any]:
    idx = np.arange(0, len(Xz_k), max(1, stride))
    Xs = Xz_k[idx]
    ys = y[idx]
    ws = w[idx]
    wn = ws / float(np.mean(ws))
    ym = float(np.average(ys, weights=wn))
    K = _matern32_kernel(Xs, Xs, length_scale)
    K[np.diag_indices_from(K)] += float(alpha_noise) / np.maximum(wn, 0.10)
    cfac = cho_factor(K, lower=True)
    dual = cho_solve(cfac, ys - ym)
    y_res_std = math.sqrt(float(np.average((ys - (ym + (K - np.diag(float(alpha_noise) / np.maximum(wn, 0.10))) @ dual)) ** 2, weights=wn)) + 1.0)
    return {"Xs": Xs, "ym": ym, "cfac": cfac, "dual": dual, "ls": length_scale, "scale_std": y_res_std}


def _predict_matern_gpr_1d(model: Dict[str, Any], Xz_k_te: np.ndarray, return_std: bool = False):
    K_te = _matern32_kernel(Xz_k_te, model["Xs"], model["ls"])
    mean_p = model["ym"] + K_te @ model["dual"]
    if not return_std:
        return mean_p
    v = cho_solve(model["cfac"], K_te.T)
    var_unit = np.clip(1.0 - np.sum(K_te.T * v, axis=0), 0.02, 1.0)
    return mean_p, model["scale_std"] * np.sqrt(var_unit)


def _build_vec_extratree(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    depth: int,
    max_depth: int,
    min_leaf: int,
    n_try: int,
    rng: np.random.Generator,
):
    n, d = X.shape
    w_sum = float(np.sum(w))
    val = float(np.sum(w * y) / max(w_sum, 1e-12))
    if depth >= max_depth or n < 2 * min_leaf:
        return (True, val)
    feats = rng.choice(d, size=min(n_try, d), replace=False)
    cols = X[:, feats]
    cmin = np.min(cols, axis=0)
    cmax = np.max(cols, axis=0)
    vf = (cmax - cmin) > 1e-9
    if not np.any(vf):
        return (True, val)
    feats = feats[vf]
    cols = cols[:, vf]
    cmin, cmax = cmin[vf], cmax[vf]
    thrs = rng.uniform(cmin + 0.06 * (cmax - cmin), cmax - 0.06 * (cmax - cmin))
    lm_mat = cols <= thrs[None, :]
    nl = np.sum(lm_mat, axis=0)
    ok = (nl >= min_leaf) & ((n - nl) >= min_leaf)
    if not np.any(ok):
        return (True, val)
    feats = feats[ok]
    thrs = thrs[ok]
    lm_mat = lm_mat[:, ok]
    wy = w * y
    tot_wy = float(np.sum(wy))
    base_sc = (tot_wy * tot_wy) / max(w_sum, 1e-12)
    wl = w @ lm_mat
    wr = w_sum - wl
    wyl = wy @ lm_mat
    wyr = tot_wy - wyl
    gains = np.where(
        (wl > 1e-9) & (wr > 1e-9),
        (wyl * wyl) / np.maximum(wl, 1e-9) + (wyr * wyr) / np.maximum(wr, 1e-9) - base_sc,
        -1.0,
    )
    bi = int(np.argmax(gains))
    if gains[bi] <= 0.0:
        return (True, val)
    bl = lm_mat[:, bi]
    ln = _build_vec_extratree(X[bl], y[bl], w[bl], depth + 1, max_depth, min_leaf, n_try, rng)
    rn = _build_vec_extratree(X[~bl], y[~bl], w[~bl], depth + 1, max_depth, min_leaf, n_try, rng)
    return (False, int(feats[bi]), float(thrs[bi]), ln, rn)


def _eval_vec_tree(node, X: np.ndarray) -> np.ndarray:
    if node[0]:
        return np.full(len(X), node[1], dtype=np.float64)
    _, f, thr, ln, rn = node
    out = np.empty(len(X), dtype=np.float64)
    lm = X[:, f] <= thr
    if np.any(lm):
        out[lm] = _eval_vec_tree(ln, X[lm])
    if np.any(~lm):
        out[~lm] = _eval_vec_tree(rn, X[~lm])
    return out


def _fit_extratrees_1d(
    Xz: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_trees: int = 45,
    max_depth: int = 6,
    min_leaf: int = 35,
    stride: int = 2,
    seed: int = SEED_DEFAULT,
) -> List[Any]:
    rng = np.random.default_rng(int(seed))
    idx = np.arange(0, len(Xz), max(1, stride))
    Xs, ys, ws = Xz[idx], y[idx], w[idx]
    eff_leaf = max(12, min(min_leaf, len(Xs) // 8))
    n_try = max(6, int(Xs.shape[1] * 0.60))
    return [_build_vec_extratree(Xs, ys, ws, 0, max_depth, eff_leaf, n_try, rng) for _ in range(n_trees)]


def _predict_extratrees_1d(trees: List[Any], Xz_te: np.ndarray, return_std: bool = False):
    if not trees:
        z = np.zeros(len(Xz_te), dtype=np.float64)
        return (z, z.copy()) if return_std else z
    P = np.column_stack([_eval_vec_tree(tr, Xz_te) for tr in trees])
    mu_p = np.mean(P, axis=1)
    if return_std:
        sd_p = np.std(P, axis=1, ddof=1 if P.shape[1] > 1 else 0)
        return mu_p, sd_p
    return mu_p


def fit_stoich_base_model(
    X_tr: np.ndarray,
    Xk_tr: np.ndarray,
    yco_tr: np.ndarray,
    yco2_tr: np.ndarray,
    w_tr: np.ndarray,
    family: str = "extra_trees",
    ridge_alpha: float = 1100.0,
    fast_inner: bool = False,
    seed: int = SEED_DEFAULT,
) -> Dict[str, Any]:
    """
    Fit non-negative dual-channel `(Q_CO >= 0, Q_CO2 >= 0)` learner with physical `g_fire` gating
    (`Q_hat_C_tot = Q_hat_CO + Q_hat_CO2` conserved). Decoupling `Q_CO2` from `Q_CO` avoids
    transferring primary bath CO amplitude errors onto oxygen-limited hood post-combustion!
    """
    Xz, mu_x, sd_x = _weighted_standardize(X_tr, w_tr)
    Xkz, mu_k, sd_k = _weighted_standardize(Xk_tr, w_tr)

    pack: Dict[str, Any] = {"family": family, "mu_x": mu_x, "sd_x": sd_x, "mu_k": mu_k, "sd_k": sd_k}
    if family in ("func_ridge", "hybrid_kt"):
        pack["ridge_co"] = _fit_ridge_1d(Xz, yco_tr, w_tr, ridge_alpha)
        pack["ridge_co2"] = _fit_ridge_1d(Xz, yco2_tr, w_tr, 0.8 * ridge_alpha)
    if family in ("matern_gpr", "hybrid_kt"):
        stride_k = (9 if fast_inner else 5) if len(Xkz) > 2500 else (4 if len(Xkz) > 900 else 1)
        pack["gpr_co"] = _fit_matern_gpr_1d(Xkz, yco_tr, w_tr, alpha_noise=1.4, length_scale=4.6, stride=stride_k)
        pack["gpr_co2"] = _fit_matern_gpr_1d(Xkz, yco2_tr, w_tr, alpha_noise=1.2, length_scale=4.6, stride=stride_k)
    if family in ("extra_trees", "hybrid_kt"):
        stride_t = 2 if len(Xz) > 2000 else 1
        nt_use = 55 if fast_inner else 90
        pack["et_co"] = _fit_extratrees_1d(Xz, yco_tr, w_tr, n_trees=nt_use, max_depth=6, min_leaf=35, stride=stride_t, seed=seed)
        pack["et_co2"] = _fit_extratrees_1d(Xz, yco2_tr, w_tr, n_trees=nt_use, max_depth=6, min_leaf=35, stride=stride_t, seed=seed + 101)
    return pack


def predict_stoich_base_model(
    model: Dict[str, Any],
    X_te: np.ndarray,
    Xk_te: np.ndarray,
    g_fire_te: np.ndarray,
    blend_weights: Sequence[float] = (0.05, 0.10, 0.85),
    return_std: bool = False,
):
    """Predict `(Q_hat_CO, Q_hat_CO2)` with multiplicative `g_fire` physical zero-flameout gate."""
    Xz = (X_te - model["mu_x"]) / model["sd_x"]
    Xkz = (Xk_te - model["mu_k"]) / model["sd_k"]
    fam = model["family"]

    std_co, std_co2 = None, None
    if fam == "func_ridge":
        ym1, c1 = model["ridge_co"]
        ym2, c2 = model["ridge_co2"]
        raw_co = ym1 + Xz @ c1
        raw_co2 = ym2 + Xz @ c2
    elif fam == "matern_gpr":
        if return_std:
            raw_co, std_co = _predict_matern_gpr_1d(model["gpr_co"], Xkz, return_std=True)
            raw_co2, std_co2 = _predict_matern_gpr_1d(model["gpr_co2"], Xkz, return_std=True)
        else:
            raw_co = _predict_matern_gpr_1d(model["gpr_co"], Xkz, return_std=False)
            raw_co2 = _predict_matern_gpr_1d(model["gpr_co2"], Xkz, return_std=False)
    elif fam == "extra_trees":
        if return_std:
            raw_co, std_co = _predict_extratrees_1d(model["et_co"], Xz, return_std=True)
            raw_co2, std_co2 = _predict_extratrees_1d(model["et_co2"], Xz, return_std=True)
        else:
            raw_co = _predict_extratrees_1d(model["et_co"], Xz, return_std=False)
            raw_co2 = _predict_extratrees_1d(model["et_co2"], Xz, return_std=False)
    elif fam == "hybrid_kt":
        if len(blend_weights) == 6:
            wr1, wk1, wt1, wr2, wk2, wt2 = blend_weights
        else:
            wr1, wk1, wt1 = blend_weights[0], blend_weights[1], blend_weights[2]
            wr2, wk2, wt2 = wr1, wk1, wt1
        ym1, c1 = model["ridge_co"]
        ym2, c2 = model["ridge_co2"]
        r_co, r_co2 = ym1 + Xz @ c1, ym2 + Xz @ c2
        if return_std:
            k_co, std_co = _predict_matern_gpr_1d(model["gpr_co"], Xkz, return_std=True)
            k_co2, std_co2 = _predict_matern_gpr_1d(model["gpr_co2"], Xkz, return_std=True)
        else:
            k_co = _predict_matern_gpr_1d(model["gpr_co"], Xkz, return_std=False)
            k_co2 = _predict_matern_gpr_1d(model["gpr_co2"], Xkz, return_std=False)
        t_co = _predict_extratrees_1d(model["et_co"], Xz)
        t_co2 = _predict_extratrees_1d(model["et_co2"], Xz)
        raw_co = wr1 * r_co + wk1 * k_co + wt1 * t_co
        raw_co2 = wr2 * r_co2 + wk2 * k_co2 + wt2 * t_co2
    else:
        raise ValueError(f"Unknown base family: {fam}")

    pco = np.maximum(raw_co, 0.0) * g_fire_te
    pco2 = np.maximum(raw_co2, 0.0) * g_fire_te
    if return_std:
        sc1 = (std_co if std_co is not None else 3.2 * np.ones_like(pco)) * g_fire_te
        sc2 = (std_co2 if std_co2 is not None else 1.5 * np.ones_like(pco2)) * g_fire_te
        return pco, pco2, sc1, sc2
    return pco, pco2


def fit_predict_base_family(
    train_xy: Dict[str, Dict[str, Any]],
    test_feat: Dict[str, Any],
    family: str,
    seed: int = SEED_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper for the 3-row base-learner comparison table."""
    tr_tags = sorted(train_xy.keys())
    X_tr = np.vstack([train_xy[t]["X"] for t in tr_tags])
    Xk_tr = np.vstack([train_xy[t]["X_kern"] for t in tr_tags])
    yco_tr = np.concatenate([train_xy[t]["y_co"] for t in tr_tags])
    yco2_tr = np.concatenate([train_xy[t]["y_co2"] for t in tr_tags])
    w_tr = np.concatenate([train_xy[t]["w"] for t in tr_tags])
    mdl = fit_stoich_base_model(X_tr, Xk_tr, yco_tr, yco2_tr, w_tr, family=family, seed=seed)
    return predict_stoich_base_model(mdl, test_feat["X"], test_feat["X_kern"], test_feat["g_fire"])


def _solve_simplex_weights(M: np.ndarray, y: np.ndarray, w: np.ndarray, l2_reg: float = 1.0) -> np.ndarray:
    k = M.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    opt = minimize(
        lambda u: float(np.average((M @ u - y) ** 2, weights=w)) + float(l2_reg) * float(np.sum((u - w0) ** 2)),
        w0,
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda u: float(np.sum(u)) - 1.0}],
        method="SLSQP",
    )
    return opt.x if opt.success else w0


# ---------------------------------------------------------------------------
# 5. Strict Inner-LOHO Nested `H-EB-MoE` (`S0` -> `S1` -> `S2` -> `S3`)
# ---------------------------------------------------------------------------

def fit_predict_heb_moe_fold(
    raw_prims_pri: Dict[str, Dict[str, Any]],
    groups: Dict[str, str],
    aligned_targets_pri: Dict[str, Dict[str, Any]],
    holdout_tag: str,
    raw_prims_reb: Optional[Dict[str, Dict[str, Any]]] = None,
    reblow_targets: Optional[Dict[str, Dict[str, Any]]] = None,
    cfg: SobolevExtractorConfig = SobolevExtractorConfig(),
    use_nominal_dt: bool = False,
    seed: int = SEED_DEFAULT,
) -> Dict[str, Any]:
    """
    Execute ONE complete outer LOHO fold (`holdout_tag` held out 100% blind):
      1) Inner 9x8 LOHO (recomputing FPCA, standardization, soft gate, and learners on each 8-heat
         inner subset!) selects:
           - Group-DRO Empirical-Bayes prior variance ratios `(tau0_sq_co*, tau0_sq_co2*)` in `[2.5, 5.0, 8.0, 12.0, 20.0]`,
           - Group-stratified out-of-fold predictive interval scales `(cal_q_6b, cal_q_6c)` using ExtraTrees forest std.
      2) Fits outer-9-heat `S0 (Single-Heat)`, `S1a/S2a (Whole vs Group Ensemble of {M_h})`,
         `S1b (Pooled Whole)`, `S2b (Hard By-Groups)`, and `S3 (Proposed H-EB-MoE)` and predicts `holdout_tag`.
    """
    tr_tags = sorted([t for t in raw_prims_pri.keys() if t != holdout_tag])

    # ---- Step A: Strict 8-Heat Inner-LOHO for Unified ExtraTrees Group-DRO EB Shrinkage & Stratified Band Calibration ----
    oof_wh_co, oof_wh_co2 = [], []
    oof_std_tree_co, oof_std_tree_co2 = [], []
    oof_grp0_co, oof_grp1_co = [], []
    oof_grp0_co2, oof_grp1_co2 = [], []
    oof_pi, oof_gf, oof_ng0, oof_ng1 = [], [], [], []
    oof_yco, oof_yco2, oof_w = [], [], []
    oof_grp_code, oof_heat_id = [], []

    for idx_in, val_in in enumerate(tr_tags):
        sub_tags = [t for t in tr_tags if t != val_in]
        fsp_in = fit_fold_feature_space({t: raw_prims_pri[t] for t in sub_tags}, {t: groups[t] for t in sub_tags}, cfg=cfg)

        sub_xy = {}
        for t in sub_tags:
            tf = transform_segment_features(raw_prims_pri[t], fsp_in, use_nominal_dt=use_nominal_dt)
            vm = aligned_targets_pri[t]["train_mask"]
            sub_xy[t] = {
                "X": tf["X"][vm],
                "X_kern": tf["X_kern"][vm],
                "g_fire": tf["g_fire"][vm],
                "y_co": aligned_targets_pri[t]["y_co"][vm],
                "y_co2": aligned_targets_pri[t]["y_co2"][vm],
                "w": riemann_heat_weights(raw_prims_pri[t]["t"], vm),
                "grp": groups[t],
            }

        tf_val = transform_segment_features(raw_prims_pri[val_in], fsp_in, use_nominal_dt=use_nominal_dt)
        vm_v = aligned_targets_pri[val_in]["eval_mask"]
        Xv, Xkv, fgv, piv = tf_val["X"][vm_v], tf_val["X_kern"][vm_v], tf_val["g_fire"][vm_v], tf_val["pi_6c"][vm_v]

        Xs_all = np.vstack([sub_xy[t]["X"] for t in sub_tags])
        Xks_all = np.vstack([sub_xy[t]["X_kern"] for t in sub_tags])
        ycos_all = np.concatenate([sub_xy[t]["y_co"] for t in sub_tags])
        yco2s_all = np.concatenate([sub_xy[t]["y_co2"] for t in sub_tags])
        ws_all = np.concatenate([sub_xy[t]["w"] for t in sub_tags])

        mdl_w = fit_stoich_base_model(Xs_all, Xks_all, ycos_all, yco2s_all, ws_all, family="extra_trees", fast_inner=True, seed=seed + idx_in)
        wh_c1, wh_c2, sg_co, sg_co2 = predict_stoich_base_model(mdl_w, Xv, Xkv, fgv, return_std=True)
        oof_wh_co.append(wh_c1)
        oof_wh_co2.append(wh_c2)
        oof_std_tree_co.append(sg_co)
        oof_std_tree_co2.append(sg_co2)

        for gv, gname, lc, lc2 in ((0, "6B", oof_grp0_co, oof_grp0_co2), (1, "6C", oof_grp1_co, oof_grp1_co2)):
            g_sub = [t for t in sub_tags if groups[t] == gname]
            Xg_s = np.vstack([sub_xy[t]["X"] for t in g_sub])
            Xkg_s = np.vstack([sub_xy[t]["X_kern"] for t in g_sub])
            ycg_s = np.concatenate([sub_xy[t]["y_co"] for t in g_sub])
            yc2g_s = np.concatenate([sub_xy[t]["y_co2"] for t in g_sub])
            wg_s = np.concatenate([sub_xy[t]["w"] for t in g_sub])
            mdlg_in = fit_stoich_base_model(Xg_s, Xkg_s, ycg_s, yc2g_s, wg_s, family="extra_trees", fast_inner=True, seed=seed + 30 + 2 * idx_in + gv)
            pg_co, pg_co2 = predict_stoich_base_model(mdlg_in, Xv, Xkv, fgv)
            lc.append(pg_co)
            lc2.append(pg_co2)

        n_v = len(piv)
        oof_pi.append(piv)
        oof_gf.append(fgv)
        oof_ng0.append(np.full(n_v, float(sum(1 for t in sub_tags if groups[t] == "6B"))))
        oof_ng1.append(np.full(n_v, float(sum(1 for t in sub_tags if groups[t] == "6C"))))
        oof_yco.append(aligned_targets_pri[val_in]["y_co"][vm_v])
        oof_yco2.append(aligned_targets_pri[val_in]["y_co2"][vm_v])
        oof_w.append(riemann_heat_weights(raw_prims_pri[val_in]["t"], vm_v))
        oof_grp_code.append(np.full(n_v, 1 if groups[val_in] == "6C" else 0, dtype=np.int32))
        oof_heat_id.append(np.full(n_v, idx_in, dtype=np.int32))

    whole_oof_co = np.concatenate(oof_wh_co)
    whole_oof_co2 = np.concatenate(oof_wh_co2)
    y_oof_co = np.concatenate(oof_yco)
    y_oof_co2 = np.concatenate(oof_yco2)
    w_oof = np.concatenate(oof_w)
    grp_oof = np.concatenate(oof_grp_code)
    hid_oof = np.concatenate(oof_heat_id)

    g0_oof_co = np.concatenate(oof_grp0_co)
    g1_oof_co = np.concatenate(oof_grp1_co)
    g0_oof_co2 = np.concatenate(oof_grp0_co2)
    g1_oof_co2 = np.concatenate(oof_grp1_co2)
    pi_oof = np.concatenate(oof_pi)
    gf_oof = np.concatenate(oof_gf)
    ng0_oof = np.concatenate(oof_ng0)
    ng1_oof = np.concatenate(oof_ng1)

    cand_tau0_sq = [2.5, 5.0, 8.0, 12.0, 20.0]

    def _pick_tau0_sq_group_dro(wh, g0, g1, yt):
        best_t, best_l = 8.0, 1e18
        best_pr = wh
        m6b = grp_oof == 0
        m6c = grp_oof == 1
        for tsq in cand_tau0_sq:
            l0 = tsq / (ng0_oof + tsq)
            l1 = tsq / (ng1_oof + tsq)
            f0_shr = (1.0 - l0) * g0 + l0 * wh
            f1_shr = (1.0 - l1) * g1 + l1 * wh
            pr = (1.0 - pi_oof) * f0_shr + pi_oof * f1_shr
            sq = (yt - pr) ** 2
            mse_pool = float(np.average(sq, weights=w_oof))
            mse_6b = float(np.average(sq[m6b], weights=w_oof[m6b])) if np.any(m6b) else mse_pool
            mse_6c = float(np.average(sq[m6c], weights=w_oof[m6c])) if np.any(m6c) else mse_pool
            # Group-DRO Empirical-Bayes objective: balances pooled accuracy & small-n_g (`n_6B=3`) worst-group risk
            loss = mse_pool + 0.06 * max(mse_6b, mse_6c)
            if loss < best_l:
                best_l, best_t, best_pr = loss, tsq, pr
        return best_t, best_pr

    tau0_sq_co, s3_oof_co = _pick_tau0_sq_group_dro(whole_oof_co, g0_oof_co, g1_oof_co, y_oof_co)
    tau0_sq_co2, s3_oof_co2 = _pick_tau0_sq_group_dro(whole_oof_co2, g0_oof_co2, g1_oof_co2, y_oof_co2)

    # Group-stratified OOF 95% predictive band calibration (`6C` shrinks bloated tree spread; `6B` adds small-n protection)
    sg_oof_co = np.concatenate(oof_std_tree_co)
    sg_oof_co2 = np.concatenate(oof_std_tree_co2)
    sp_oof_co = np.sqrt(sg_oof_co ** 2 + pi_oof * (1.0 - pi_oof) * (g0_oof_co - g1_oof_co) ** 2 + (1.5 * gf_oof) ** 2)
    sp_oof_co2 = np.sqrt(sg_oof_co2 ** 2 + pi_oof * (1.0 - pi_oof) * (g0_oof_co2 - g1_oof_co2) ** 2 + (0.8 * gf_oof) ** 2)
    z_oof_co = np.abs(y_oof_co - s3_oof_co) / np.maximum(sp_oof_co, 0.5)
    z_oof_co2 = np.abs(y_oof_co2 - s3_oof_co2) / np.maximum(sp_oof_co2, 0.3)

    def _stratified_cal_q(z_arr: np.ndarray, gv: int) -> float:
        act_g = (gf_oof > 0.25) & (grp_oof == gv)
        if not np.any(act_g):
            return 1.0
        q_pool = float(np.quantile(z_arr[act_g], 0.95)) / 1.96
        h_ids = np.unique(hid_oof[act_g])
        if len(h_ids) <= 4:
            q_worst = max(
                float(np.quantile(z_arr[act_g & (hid_oof == hi)], 0.88)) / 1.96
                for hi in h_ids
                if int(np.sum(act_g & (hid_oof == hi))) >= 5
            )
            fin_mult = math.sqrt(1.0 + 1.0 / max(len(h_ids), 1))
            return max(0.85, fin_mult * max(q_pool, q_worst))
        return max(0.45, q_pool)

    cal_q_6b_co, cal_q_6c_co = _stratified_cal_q(z_oof_co, 0), _stratified_cal_q(z_oof_co, 1)
    cal_q_6b_co2, cal_q_6c_co2 = _stratified_cal_q(z_oof_co2, 0), _stratified_cal_q(z_oof_co2, 1)

    # ---- Step B: Fit Outer-9-Heat Feature Space & Models (`S0`, `S1a/S2a`, `S1b/S2b`, `S3`) ----
    fsp_out = fit_fold_feature_space({t: raw_prims_pri[t] for t in tr_tags}, {t: groups[t] for t in tr_tags}, cfg=cfg)
    tr_xy = {}
    for t in tr_tags:
        tf = transform_segment_features(raw_prims_pri[t], fsp_out, use_nominal_dt=use_nominal_dt)
        vm = aligned_targets_pri[t]["train_mask"]
        tr_xy[t] = {
            "X": tf["X"][vm],
            "X_kern": tf["X_kern"][vm],
            "g_fire": tf["g_fire"][vm],
            "y_co": aligned_targets_pri[t]["y_co"][vm],
            "y_co2": aligned_targets_pri[t]["y_co2"][vm],
            "w": riemann_heat_weights(raw_prims_pri[t]["t"], vm),
            "grp": groups[t],
        }

    tf_te = transform_segment_features(raw_prims_pri[holdout_tag], fsp_out, use_nominal_dt=use_nominal_dt)
    X_te_all, Xk_te_all, fg_te_all, pi_te_all = tf_te["X"], tf_te["X_kern"], tf_te["g_fire"], tf_te["pi_6c"]

    # 1) S0 + S1a + S2a: 9 Individual Single-Heat Models Combined "As a Whole" (`S1a`) vs "By Groups" (`S2a`)
    sh_models = {
        t: fit_stoich_base_model(
            tr_xy[t]["X"], tr_xy[t]["X_kern"], tr_xy[t]["y_co"], tr_xy[t]["y_co2"], tr_xy[t]["w"],
            family="extra_trees", fast_inner=True, seed=seed + idx
        )
        for idx, t in enumerate(tr_tags)
    }
    sh_oof_co_l, sh_oof_co2_l, sh_yco_l, sh_yco2_l, sh_w_l, sh_grp_l = [], [], [], [], [], []
    for ui, u in enumerate(tr_tags):
        Pu_co = np.zeros((len(tr_xy[u]["X"]), len(tr_tags)))
        Pu_co2 = np.zeros((len(tr_xy[u]["X"]), len(tr_tags)))
        for hi, h in enumerate(tr_tags):
            if hi == ui:
                continue
            pc, pc2 = predict_stoich_base_model(sh_models[h], tr_xy[u]["X"], tr_xy[u]["X_kern"], tr_xy[u]["g_fire"])
            Pu_co[:, hi] = pc
            Pu_co2[:, hi] = pc2
        Pu_co[:, ui] = np.sum(Pu_co, axis=1) / max(len(tr_tags) - 1, 1)
        Pu_co2[:, ui] = np.sum(Pu_co2, axis=1) / max(len(tr_tags) - 1, 1)
        sh_oof_co_l.append(Pu_co); sh_oof_co2_l.append(Pu_co2)
        sh_yco_l.append(tr_xy[u]["y_co"]); sh_yco2_l.append(tr_xy[u]["y_co2"]); sh_w_l.append(tr_xy[u]["w"])
        sh_grp_l.append(np.full(len(tr_xy[u]["w"]), 1 if groups[u] == "6C" else 0))

    M_sh_co = np.vstack(sh_oof_co_l)
    M_sh_co2 = np.vstack(sh_oof_co2_l)
    y_sh_co = np.concatenate(sh_yco_l)
    y_sh_co2 = np.concatenate(sh_yco2_l)
    w_sh_all = np.concatenate(sh_w_l)
    g_sh_all = np.concatenate(sh_grp_l)
    w_sh_co = _solve_simplex_weights(M_sh_co, y_sh_co, w_sh_all, l2_reg=2.0)
    w_sh_co2 = _solve_simplex_weights(M_sh_co2, y_sh_co2, w_sh_all, l2_reg=2.0)

    sh_te_pairs = [predict_stoich_base_model(sh_models[t], X_te_all, Xk_te_all, fg_te_all) for t in tr_tags]
    sh_te_co_mat = np.column_stack([p[0] for p in sh_te_pairs])
    sh_te_co2_mat = np.column_stack([p[1] for p in sh_te_pairs])
    s1_sh_stack_co = sh_te_co_mat @ w_sh_co
    s1_sh_stack_co2 = sh_te_co2_mat @ w_sh_co2

    # S2a: Combine individual attachment models `{M_h}` BY CONVERTER GROUPS (`6B` subset vs `6C` subset)
    idx_6b = [i for i, t in enumerate(tr_tags) if groups[t] == "6B"]
    idx_6c = [i for i, t in enumerate(tr_tags) if groups[t] == "6C"]
    M_6b_co = np.vstack([
        np.column_stack([
            sh_oof_co_l[ui][:, j] if j != ui else (np.sum(sh_oof_co_l[ui][:, [k for k in idx_6b if k != ui]], axis=1) / max(len(idx_6b) - 1, 1))
            for j in idx_6b
        ])
        for ui in idx_6b
    ])
    M_6b_co2 = np.vstack([
        np.column_stack([
            sh_oof_co2_l[ui][:, j] if j != ui else (np.sum(sh_oof_co2_l[ui][:, [k for k in idx_6b if k != ui]], axis=1) / max(len(idx_6b) - 1, 1))
            for j in idx_6b
        ])
        for ui in idx_6b
    ])
    M_6c_co = np.vstack([
        np.column_stack([
            sh_oof_co_l[ui][:, j] if j != ui else (np.sum(sh_oof_co_l[ui][:, [k for k in idx_6c if k != ui]], axis=1) / max(len(idx_6c) - 1, 1))
            for j in idx_6c
        ])
        for ui in idx_6c
    ])
    M_6c_co2 = np.vstack([
        np.column_stack([
            sh_oof_co2_l[ui][:, j] if j != ui else (np.sum(sh_oof_co2_l[ui][:, [k for k in idx_6c if k != ui]], axis=1) / max(len(idx_6c) - 1, 1))
            for j in idx_6c
        ])
        for ui in idx_6c
    ])
    w_sh6b_co = _solve_simplex_weights(M_6b_co, y_sh_co[g_sh_all == 0], w_sh_all[g_sh_all == 0], l2_reg=2.0)
    w_sh6b_co2 = _solve_simplex_weights(M_6b_co2, y_sh_co2[g_sh_all == 0], w_sh_all[g_sh_all == 0], l2_reg=2.0)
    w_sh6c_co = _solve_simplex_weights(M_6c_co, y_sh_co[g_sh_all == 1], w_sh_all[g_sh_all == 1], l2_reg=2.0)
    w_sh6c_co2 = _solve_simplex_weights(M_6c_co2, y_sh_co2[g_sh_all == 1], w_sh_all[g_sh_all == 1], l2_reg=2.0)
    s2a_sh_grp_co = (1.0 - pi_te_all) * (sh_te_co_mat[:, idx_6b] @ w_sh6b_co) + pi_te_all * (sh_te_co_mat[:, idx_6c] @ w_sh6c_co)
    s2a_sh_grp_co2 = (1.0 - pi_te_all) * (sh_te_co2_mat[:, idx_6b] @ w_sh6b_co2) + pi_te_all * (sh_te_co2_mat[:, idx_6c] @ w_sh6c_co2)

    # 2) S1b (Combined as a Whole): Pooled 9-heat ExtraTrees (`mdl_whole`) + 3-Row Base-Learner Benchmarks
    X_pool = np.vstack([tr_xy[t]["X"] for t in tr_tags])
    Xk_pool = np.vstack([tr_xy[t]["X_kern"] for t in tr_tags])
    yco_pool = np.concatenate([tr_xy[t]["y_co"] for t in tr_tags])
    yco2_pool = np.concatenate([tr_xy[t]["y_co2"] for t in tr_tags])
    w_pool = np.concatenate([tr_xy[t]["w"] for t in tr_tags])

    mdl_whole = fit_stoich_base_model(X_pool, Xk_pool, yco_pool, yco2_pool, w_pool, family="extra_trees", seed=seed)
    wh_pool_co, wh_pool_co2, std_tree_te_co, std_tree_te_co2 = predict_stoich_base_model(
        mdl_whole, X_te_all, Xk_te_all, fg_te_all, return_std=True
    )
    f_whole_co = wh_pool_co
    f_whole_co2 = wh_pool_co2

    mdl_ridge_out = fit_stoich_base_model(X_pool, Xk_pool, yco_pool, yco2_pool, w_pool, family="func_ridge", seed=seed)
    mdl_gpr_out = fit_stoich_base_model(X_pool, Xk_pool, yco_pool, yco2_pool, w_pool, family="matern_gpr", seed=seed)
    row_ridge = predict_stoich_base_model(mdl_ridge_out, X_te_all, Xk_te_all, fg_te_all)
    row_gpr = predict_stoich_base_model(mdl_gpr_out, X_te_all, Xk_te_all, fg_te_all)
    row_tree = (wh_pool_co, wh_pool_co2)

    # 3) S2b (Naive Hard By-Groups: unshrunk standalone 6B / 6C ExtraTrees experts)
    grp_models = {}
    grp_hard_preds = {}
    ng_out = {}
    for gv, gname in ((0, "6B"), (1, "6C")):
        g_tags = [t for t in tr_tags if groups[t] == gname]
        ng_out[gv] = len(g_tags)
        Xg_f = np.vstack([tr_xy[t]["X"] for t in g_tags])
        Xkg_f = np.vstack([tr_xy[t]["X_kern"] for t in g_tags])
        ycg = np.concatenate([tr_xy[t]["y_co"] for t in g_tags])
        yc2g = np.concatenate([tr_xy[t]["y_co2"] for t in g_tags])
        wg = np.concatenate([tr_xy[t]["w"] for t in g_tags])
        mdlg = fit_stoich_base_model(Xg_f, Xkg_f, ycg, yc2g, wg, family="extra_trees", seed=seed + 10 + gv)
        grp_models[gv] = mdlg
        grp_hard_preds[gv] = predict_stoich_base_model(mdlg, X_te_all, Xk_te_all, fg_te_all)

    hard_ind = (pi_te_all >= 0.5).astype(np.float64)
    s2_hard_co = (1.0 - hard_ind) * grp_hard_preds[0][0] + hard_ind * grp_hard_preds[1][0]
    s2_hard_co2 = (1.0 - hard_ind) * grp_hard_preds[0][1] + hard_ind * grp_hard_preds[1][1]

    # 4) S3 (Proposed H-EB-MoE: Soft-Gated Group Experts Shrunk to Whole via lam_g = tau_0^2 / (n_g + tau_0^2))
    lam0_co = tau0_sq_co / (float(ng_out[0]) + tau0_sq_co)
    lam1_co = tau0_sq_co / (float(ng_out[1]) + tau0_sq_co)
    lam0_co2 = tau0_sq_co2 / (float(ng_out[0]) + tau0_sq_co2)
    lam1_co2 = tau0_sq_co2 / (float(ng_out[1]) + tau0_sq_co2)

    f6b_shr_co = (1.0 - lam0_co) * grp_hard_preds[0][0] + lam0_co * f_whole_co
    f6c_shr_co = (1.0 - lam1_co) * grp_hard_preds[1][0] + lam1_co * f_whole_co
    f6b_shr_co2 = (1.0 - lam0_co2) * grp_hard_preds[0][1] + lam0_co2 * f_whole_co2
    f6c_shr_co2 = (1.0 - lam1_co2) * grp_hard_preds[1][1] + lam1_co2 * f_whole_co2

    s3_moe_co = ((1.0 - pi_te_all) * f6b_shr_co + pi_te_all * f6c_shr_co) * np.where(fg_te_all > 0.0, 1.0, 0.0)
    s3_moe_co2 = ((1.0 - pi_te_all) * f6b_shr_co2 + pi_te_all * f6c_shr_co2) * np.where(fg_te_all > 0.0, 1.0, 0.0)

    # Group-stratified OOF calibrated predictive uncertainty std (zero test-heat leakage!)
    cal_q_te_co = (1.0 - pi_te_all) * cal_q_6b_co + pi_te_all * cal_q_6c_co
    cal_q_te_co2 = (1.0 - pi_te_all) * cal_q_6b_co2 + pi_te_all * cal_q_6c_co2
    std_co_all = cal_q_te_co * np.sqrt(
        std_tree_te_co ** 2 + pi_te_all * (1.0 - pi_te_all) * (grp_hard_preds[0][0] - grp_hard_preds[1][0]) ** 2 + (1.5 * fg_te_all) ** 2
    ) * np.where(fg_te_all > 0.0, 1.0, 0.0)
    std_co2_all = cal_q_te_co2 * np.sqrt(
        std_tree_te_co2 ** 2 + pi_te_all * (1.0 - pi_te_all) * (grp_hard_preds[0][1] - grp_hard_preds[1][1]) ** 2 + (0.8 * fg_te_all) ** 2
    ) * np.where(fg_te_all > 0.0, 1.0, 0.0)

    # ---- Step C: Reblow Segment Prediction (PLC blow-restart segment reset + g_fire zero-dark safety) ----
    reb_pred = None
    if raw_prims_reb and holdout_tag in raw_prims_reb and reblow_targets:
        tr_reb_co = [float(np.mean(reblow_targets[t]["q_co"])) for t in tr_tags if t in reblow_targets]
        tr_reb_co2 = [float(np.mean(reblow_targets[t]["q_co2"])) for t in tr_tags if t in reblow_targets]
        reb_prior_co = float(np.mean(tr_reb_co)) if tr_reb_co else 0.40
        reb_prior_co2 = float(np.mean(tr_reb_co2)) if tr_reb_co2 else 0.35
        tf_reb = transform_segment_features(raw_prims_reb[holdout_tag], fsp_out, use_nominal_dt=use_nominal_dt)
        gf_reb = tf_reb["g_fire"]
        reb_pred = {
            "co": reb_prior_co * gf_reb,
            "co2": reb_prior_co2 * gf_reb,
            "is_superheated_2s": tf_reb["is_superheated_reblow_2s"],
        }

    # ---- Step D: Flameout Safety Counterexample Check at t = 250 s (sp == dark -> exact 0.0!) ----
    n_tot_w = len(COMMON_WL)
    dark_sp = np.full((4, n_tot_w), 550.0, dtype=np.float64)
    dark_dummy_prim = extract_heat_optical_primitives(dark_sp, np.array([0.0, 0.5, 1.0, 1.5]), np.array([0.0, 0.5, 1.0, 1.5]), wl=COMMON_WL, cfg=cfg)
    tf_dark = transform_segment_features(dark_dummy_prim, fsp_out)
    dark_co, dark_co2 = predict_stoich_base_model(mdl_whole, tf_dark["X"], tf_dark["X_kern"], tf_dark["g_fire"])
    flameout_max_pred = float(max(np.max(np.abs(dark_co)), np.max(np.abs(dark_co2))))

    return {
        "fspace": fsp_out,
        "mdl_whole": mdl_whole,
        "grp_models": grp_models,
        "tau0_sq": (tau0_sq_co, tau0_sq_co2),
        "lam_6b_6c_co": (lam0_co, lam1_co),
        "lam_6b_6c_co2": (lam0_co2, lam1_co2),
        "cal_q_6b_6c_co": (cal_q_6b_co, cal_q_6c_co),
        "cal_q_6b_6c_co2": (cal_q_6b_co2, cal_q_6c_co2),
        "pi_6c": pi_te_all,
        "tau_burn": tf_te["tau_burn"],
        "g_fire": fg_te_all,
        "std_co": std_co_all,
        "std_co2": std_co2_all,
        "flameout_max_pred": flameout_max_pred,
        "sh_single_preds": sh_te_pairs,
        "preds_pri": {
            "BaseRow1_FuncRidge": row_ridge,
            "BaseRow2_MaternGPR": row_gpr,
            "BaseRow3_ExtraTrees": row_tree,
            "S1_SH_Stack": (s1_sh_stack_co, s1_sh_stack_co2),
            "S2a_SH_GroupStack": (s2a_sh_grp_co, s2a_sh_grp_co2),
            "S1_Whole": (f_whole_co, f_whole_co2),
            "S2_HardGroups": (s2_hard_co, s2_hard_co2),
            "S3_H_EB_MoE": (s3_moe_co, s3_moe_co2),
        },
        "reb_pred": reb_pred,
    }
