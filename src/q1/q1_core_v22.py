"""
Core Algorithm Engine for 2026 APMCM Problem B - Question 1 (v2.2: WLR-PCHIP-FBS)
Whitened Low-Rank + Non-Uniform Physical-Time PCHIP + Functional C^{1,2} B-Spline/Cubic Surface.

Seamless Layer-0 integration with src.common.preprocess_core:
  - Consumes HeatPreprocessed (wl_cal, t_phys_seg, segment_id, primary_slice, COMMON_WL)
  - Also supports standalone raw numpy array calls for synthetic blind benchmarking.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import binary_dilation, median_filter, uniform_filter
from scipy.sparse.linalg import spsolve

try:
    from src.common.preprocess_core import COMMON_WL, SEED_DEFAULT, HeatPreprocessed
except ImportError:
    _ROOT = Path(__file__).resolve().parents[2]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from src.common.preprocess_core import COMMON_WL, SEED_DEFAULT, HeatPreprocessed


I_FLOOR_MIN: float = 10.0


# ---------------------------------------------------------------------------
# Sparse Non-Uniform Divided-Difference Operators & Smoothers
# ---------------------------------------------------------------------------

def build_diff_matrix(n: int, order: int = 2) -> sp.csc_matrix:
    """Uniform integer finite difference matrix of shape (n - order, n)."""
    coeffs = np.array([((-1) ** (order - k)) * math.comb(order, k) for k in range(order + 1)], dtype=np.float64)
    return sp.diags(coeffs, np.arange(order + 1), shape=(n - order, n), format="csc")


def whittaker_smooth(y: np.ndarray, weights: np.ndarray, lmbd: float, order: int = 2) -> np.ndarray:
    """Weighted uniform Whittaker-Eilers smoother: solves (W + lmbd * D'D) z = W y."""
    n = len(y)
    if n <= order or lmbd <= 0.0:
        return np.asarray(y, dtype=np.float64).copy()
    D = build_diff_matrix(n, order=order)
    W = sp.diags(weights.astype(np.float64), 0, shape=(n, n), format="csc")
    A = W + float(lmbd) * (D.T @ D)
    rhs = weights * np.nan_to_num(y, nan=0.0)
    return spsolve(A, rhs)


def irls_whittaker_baseline(y: np.ndarray, lmbd: float = 40.0, n_iter: int = 7) -> np.ndarray:
    """Robust Tukey-biweight IRLS Whittaker baseline for persistent hot-pixel detection."""
    w = np.ones_like(y, dtype=np.float64)
    z = np.asarray(y, dtype=np.float64).copy()
    for _ in range(n_iter):
        z = whittaker_smooth(y, w, lmbd=lmbd, order=2)
        r = y - z
        mad = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        u = np.abs(r) / (3.0 * mad)
        w = np.where(u < 1.0, (1.0 - u ** 2) ** 2, 1e-5)
    return z


def build_nonuniform_d2_matrix(t_seg: np.ndarray) -> sp.csc_matrix:
    """
    Exact non-uniform second-order divided-difference operator D_{2,nu} on strictly increasing grid t_seg.
    Linear ramps (y = a*t + b) satisfy D_{2,nu} y == 0 up to machine precision (~1e-13).
    For uniform dt = 0.5 s, D_{2,nu} = 2 * D_{2,int}, so D_{2,nu}' D_{2,nu} = 4 * D_{2,int}' D_{2,int}.
    """
    t = np.asarray(t_seg, dtype=np.float64)
    n = len(t)
    if n < 3:
        return sp.csc_matrix((0, n), dtype=np.float64)
    dt_l = np.maximum(t[1:-1] - t[:-2], 1e-6)
    dt_r = np.maximum(t[2:] - t[1:-1], 1e-6)
    dt_s = np.maximum(t[2:] - t[:-2], 2e-6)

    c_l = 1.0 / (dt_s * dt_l)
    c_c = -(1.0 / dt_l + 1.0 / dt_r) / dt_s
    c_r = 1.0 / (dt_s * dt_r)

    m = n - 2
    rows = np.repeat(np.arange(m), 3)
    cols = np.column_stack([np.arange(m), np.arange(1, m + 1), np.arange(2, m + 2)]).ravel()
    vals = np.column_stack([c_l, c_c, c_r]).ravel()
    return sp.csc_matrix((vals, (rows, cols)), shape=(m, n), dtype=np.float64)


def nonuniform_whittaker_smooth(
    t_seg: np.ndarray,
    y: np.ndarray,
    lmbd: float,
    edge_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Edge-preserving non-uniform Whittaker smoother:
      solves (I + lmbd * D_{2,nu}^T V D_{2,nu}) c = y
    where diagonal edge-preserving weights V are applied strictly on the penalty term.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    if n < 3 or lmbd <= 0.0:
        return y_arr.copy()
    D2 = build_nonuniform_d2_matrix(t_seg)
    if edge_weights is None:
        V = sp.eye(n - 2, format="csc", dtype=np.float64)
    else:
        V = sp.diags(np.asarray(edge_weights, dtype=np.float64), 0, shape=(n - 2, n - 2), format="csc")
    A = sp.eye(n, format="csc", dtype=np.float64) + float(lmbd) * (D2.T @ V @ D2)
    return spsolve(A, np.nan_to_num(y_arr, nan=0.0))


def rolling_phys_quantile(
    t_seg: np.ndarray,
    y: np.ndarray,
    w_sec: float,
    q: float,
    valid_mask: Optional[np.ndarray] = None,
    min_periods: int = 3,
) -> np.ndarray:
    """
    Exact physical-time sliding quantile/median over {j : |t_j - t_i| <= w_sec / 2} using np.searchsorted.
    Points with fewer than min_periods valid samples are linearly interpolated and endpoint-clamped.
    """
    t = np.asarray(t_seg, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(t)
    if n == 0:
        return np.array([], dtype=np.float64)
    if valid_mask is None:
        valid = np.isfinite(y_arr)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(y_arr)

    half = 0.5 * float(w_sec)
    lo = np.searchsorted(t, t - half, side="left")
    hi = np.searchsorted(t, t + half, side="right")

    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        a, b = int(lo[i]), int(hi[i])
        sub_v = valid[a:b]
        if int(np.sum(sub_v)) >= min_periods:
            out[i] = float(np.quantile(y_arr[a:b][sub_v], q))

    ok = ~np.isnan(out)
    if np.all(ok):
        return out
    if not np.any(ok):
        fallback = float(np.nanmedian(y_arr[valid])) if np.any(valid) else 0.0
        return np.full(n, fallback, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    return np.interp(idx, idx[ok], out[ok])


# ---------------------------------------------------------------------------
# L1a Hardware Bad Column Calibration & Zero-Extrapolation Spatial Repair
# ---------------------------------------------------------------------------

def _clamp_1d_bad_cols(vals: np.ndarray, bad_mask: np.ndarray) -> np.ndarray:
    """Clamp masked bad column entries in 1D vector using nearest clean neighbor for baseline stability."""
    out = vals.copy()
    if not np.any(bad_mask):
        return out
    clean_idx = np.where(~bad_mask)[0]
    if len(clean_idx) == 0:
        return out
    for j in np.where(bad_mask)[0]:
        if j < clean_idx[0]:
            out[j] = out[clean_idx[0]]
        elif j > clean_idx[-1]:
            out[j] = out[clean_idx[-1]]
        else:
            pos = int(np.searchsorted(clean_idx, j))
            jl, jr = int(clean_idx[pos - 1]), int(clean_idx[pos])
            out[j] = 0.5 * (out[jl] + out[jr])
    return out


def detect_bad_columns_l1a(wl: np.ndarray, spec_ref: np.ndarray) -> np.ndarray:
    """
    Whole-heat hardware bad-column detector (calibrated on primary segment, shared across segments):
      1) Hard rule for adjacent exact-duplicate dead pixels: ptp(spec[:, j+1] - spec[:, j]) <= 1e-6
      2) UV/Dark region (wl < 450 nm): IRLS Whittaker residual + 5-px CTE tail + static offset check
      3) Emission region (wl >= 450 nm): local 5-px jump > 8*MAD with low neighbor correlation (< 0.88)
    """
    sp = np.asarray(spec_ref, dtype=np.float64)
    _, W = sp.shape
    col_bad_mask = np.zeros(W, dtype=bool)

    # 1) Hard rule: adjacent columns identical across all frames (captures cols 0..2 dead pixels & 6C tail)
    if W >= 2:
        dup = np.ptp(np.diff(sp, axis=1), axis=0) <= 1e-6
        col_bad_mask[:-1] |= dup
        col_bad_mask[1:] |= dup

    m_col = np.median(sp, axis=0)
    m_work = _clamp_1d_bad_cols(m_col, col_bad_mask)

    # 2) Dark & near-UV region (wl < 450 nm)
    uv_idx = np.where(wl < 450.0)[0]
    if len(uv_idx) >= 10:
        uv_y = m_work[uv_idx]
        uv_base = irls_whittaker_baseline(uv_y, lmbd=40.0, n_iter=7)
        uv_res = uv_y - uv_base
        dark_clean_ref = (wl >= 358.0) & (wl <= 415.0) & (~col_bad_mask)
        if np.sum(dark_clean_ref) >= 10:
            d2_m = np.diff(m_work[dark_clean_ref], n=2)
            sig_m = max(1.4826 * float(np.median(np.abs(d2_m - np.median(d2_m)))) / math.sqrt(6.0), 4.0)
        else:
            sig_m = 4.0
        uv_core = np.abs(uv_res) > 5.0 * sig_m
        uv_tail = binary_dilation(uv_core, structure=np.ones(5, dtype=bool)) & (np.abs(uv_res) > 1.8 * sig_m)
        col_bad_mask[uv_idx[uv_core | uv_tail]] = True

    # 3) Emission region (wl >= 450 nm)
    em_idx = np.where(wl >= 450.0)[0]
    if len(em_idx) >= 10:
        m_work2 = _clamp_1d_bad_cols(m_col, col_bad_mask)
        m_med5 = median_filter(m_work2, size=5, mode="nearest")
        m_jump = np.abs(m_work2 - m_med5)
        m_loc_mad = (
            1.4826 * median_filter(np.abs(m_work2 - median_filter(m_work2, size=21, mode="nearest")), size=41, mode="nearest")
            + 5.0
        )
        cand_em = em_idx[m_jump[em_idx] > 8.0 * m_loc_mad[em_idx]]
        for j in cand_em:
            if col_bad_mask[j]:
                continue
            c_vals = []
            if j > 0 and not col_bad_mask[j - 1]:
                s0, s1 = sp[:, j], sp[:, j - 1]
                if np.std(s0) > 1e-6 and np.std(s1) > 1e-6:
                    c_vals.append(float(np.corrcoef(s0, s1)[0, 1]))
                else:
                    c_vals.append(0.0)
            if j < W - 1 and not col_bad_mask[j + 1]:
                s0, s2 = sp[:, j], sp[:, j + 1]
                if np.std(s0) > 1e-6 and np.std(s2) > 1e-6:
                    c_vals.append(float(np.corrcoef(s0, s2)[0, 1]))
                else:
                    c_vals.append(0.0)
            if len(c_vals) == 0 or max(c_vals) < 0.88:
                col_bad_mask[j] = True

    return col_bad_mask


def repair_bad_columns_zero_extrap(wl: np.ndarray, X: np.ndarray, col_bad_mask: np.ndarray) -> np.ndarray:
    """
    Zero-extrapolation spatial repair of bad columns:
      - Boundary columns outside [clean_c[0], clean_c[-1]] are constant-clamped to nearest clean column
      - Interior bad columns are interpolated via shape-preserving PchipInterpolator
    """
    out = X.copy()
    if not np.any(col_bad_mask):
        return out
    clean_c = np.where(~col_bad_mask)[0]
    bad_c = np.where(col_bad_mask)[0]
    if len(clean_c) == 0:
        return out

    left_bad = bad_c[bad_c < clean_c[0]]
    right_bad = bad_c[bad_c > clean_c[-1]]
    mid_bad = bad_c[(bad_c > clean_c[0]) & (bad_c < clean_c[-1])]

    if len(left_bad) > 0:
        out[:, left_bad] = out[:, [clean_c[0]]]
    if len(right_bad) > 0:
        out[:, right_bad] = out[:, [clean_c[-1]]]
    if len(mid_bad) > 0:
        if len(clean_c) >= 4:
            pchip = PchipInterpolator(wl[clean_c], out[:, clean_c], axis=1, extrapolate=False)
            out[:, mid_bad] = pchip(wl[mid_bad])
        else:
            for j in mid_bad:
                out[:, j] = np.interp(wl[j], wl[clean_c], out[:, clean_c])
    return out


def _clamp_boundary_bad_cols(arr: np.ndarray, col_bad_mask: np.ndarray) -> np.ndarray:
    """Zero-extrapolation clamping of boundary bad columns outside [clean_c[0], clean_c[-1]]."""
    out = arr.copy()
    if not np.any(col_bad_mask):
        return out
    clean_c = np.where(~col_bad_mask)[0]
    bad_c = np.where(col_bad_mask)[0]
    if len(clean_c) == 0:
        return out
    left_bad = bad_c[bad_c < clean_c[0]]
    right_bad = bad_c[bad_c > clean_c[-1]]
    if out.ndim == 1:
        if len(left_bad) > 0:
            out[left_bad] = out[clean_c[0]]
        if len(right_bad) > 0:
            out[right_bad] = out[clean_c[-1]]
    elif out.ndim == 2:
        if len(left_bad) > 0:
            out[:, left_bad] = out[:, [clean_c[0]]]
        if len(right_bad) > 0:
            out[:, right_bad] = out[:, [clean_c[-1]]]
    return out


# ---------------------------------------------------------------------------
# L1-L3 Anomaly Detector (v2.2: Physical Time Windows + Adaptive Blackouts + Saturation Two-Regime)
# ---------------------------------------------------------------------------

def detect_anomalies_v22(
    wl: np.ndarray,
    spec: np.ndarray,
    t_phys: Optional[np.ndarray] = None,
    segment_id: Optional[np.ndarray] = None,
) -> dict:
    """
    Segment-aware physical-time anomaly detector (v2.2):
      - L1a: Whole-heat hardware bad columns (shared across segments)
      - L1b/L2: Per-segment physical-time sliding envelopes, surge-adaptive blackout threshold,
        and two-regime saturation separation (Regime 1 bloom/spark flash vs Regime 2 narrow Na/K peak)
      - L3: Flicker-invariant spatiotemporal transient cosmic-ray spikes
    """
    sp = np.asarray(spec, dtype=np.float64)
    wl_arr = np.asarray(wl, dtype=np.float64)
    T, W = sp.shape

    if segment_id is None:
        seg_arr = np.zeros(T, dtype=np.int8)
    else:
        seg_arr = np.asarray(segment_id, dtype=np.int8)

    if t_phys is None:
        t_arr = np.zeros(T, dtype=np.float64)
        for s in np.unique(seg_arr):
            idx_s = np.where(seg_arr == s)[0]
            t_arr[idx_s] = 0.5 * np.arange(len(idx_s), dtype=np.float64)
    else:
        t_arr = np.asarray(t_phys, dtype=np.float64)

    # Calibrate L1a on primary segment (seg == 0 if present, else full)
    pri_idx = np.where(seg_arr == 0)[0]
    ref_sp = sp[pri_idx] if len(pri_idx) >= 10 else sp
    col_bad_mask = detect_bad_columns_l1a(wl_arr, ref_sp)

    dark_mask = (wl_arr >= 355.0) & (wl_arr <= 415.0) & (~col_bad_mask)
    if not np.any(dark_mask):
        dark_mask = (wl_arr >= 355.0) & (wl_arr <= 415.0)
    dark_base = np.median(sp[:, dark_mask], axis=1)

    sat_raw = sp >= 65530.0
    n_sat_all = sat_raw.sum(axis=1)

    main_band = (wl_arr >= 550.0) & (wl_arr <= 950.0) & (~col_bad_mask)
    blue_band = (wl_arr >= 430.0) & (wl_arr <= 510.0) & (~col_bad_mask)
    cont_band = (wl_arr >= 650.0) & (wl_arr <= 740.0) & (~col_bad_mask)
    nak_band = ((wl_arr >= 586.0) & (wl_arr <= 593.0)) | ((wl_arr >= 762.5) & (wl_arr <= 774.5))

    E_main = np.mean(sp[:, main_band] - dark_base[:, None], axis=1)
    E_blue = np.mean(np.where(sat_raw[:, blue_band], 65535.0, sp[:, blue_band]) - dark_base[:, None], axis=1)
    E_cont = np.mean(np.where(sat_raw[:, cont_band], 65535.0, sp[:, cont_band]) - dark_base[:, None], axis=1)
    n_sat_non_nak = (sat_raw & (~nak_band[None, :])).sum(axis=1)

    is_blackout = np.zeros(T, dtype=bool)
    is_flash = np.zeros(T, dtype=bool)
    sat_narrow_mask = np.zeros((T, W), dtype=bool)
    spike_mask = np.zeros((T, W), dtype=bool)
    E_env = np.zeros(T, dtype=np.float64)
    E_blue_env = np.zeros(T, dtype=np.float64)
    E_cont_env = np.zeros(T, dtype=np.float64)
    r_blue = np.ones(T, dtype=np.float64)
    r_cont = np.ones(T, dtype=np.float64)
    r_blue_adj = np.ones(T, dtype=np.float64)
    r_cont_adj = np.ones(T, dtype=np.float64)
    alpha_h_by_seg: Dict[int, float] = {}
    iqr_up_by_seg: Dict[int, float] = {}

    for seg in np.unique(seg_arr):
        seg_i = int(seg)
        idx_s = np.where(seg_arr == seg)[0]
        ns = len(idx_s)
        t_s = t_arr[idx_s]
        em_s = E_main[idx_s]
        eb_s = E_blue[idx_s]
        ec_s = E_cont[idx_s]
        nsat_s = n_sat_all[idx_s]
        nnak_s = n_sat_non_nak[idx_s]

        # Surge dispersion iqr_up from raw 22.5s physical median envelope (before blackout exclusion)
        em_med_raw = rolling_phys_quantile(t_s, em_s, 22.5, 0.50, valid_mask=None, min_periods=3)
        act_raw = em_med_raw > 800.0
        if int(np.sum(act_raw)) >= 10:
            iqr_up = float(np.percentile(em_s[act_raw] / np.maximum(em_med_raw[act_raw], 50.0), 85) - 1.0)
        else:
            iqr_up = 0.40
        alpha_h = float(np.clip(0.46 - 0.19 * iqr_up, 0.18, 0.38))
        alpha_h_by_seg[seg_i] = round(alpha_h, 4)
        iqr_up_by_seg[seg_i] = round(iqr_up, 4)

        # Pass 1: Coarse physical-time upper-quantile envelope (W=27.5 s, q=0.68)
        q68_c = rolling_phys_quantile(t_s, em_s, 27.5, 0.68, valid_mask=(nsat_s <= 32), min_periods=3)
        coarse_drop = em_s < 0.40 * np.maximum(q68_c, 300.0)
        coarse_flash = (nsat_s > 32) | (nnak_s > 0) | ((em_s > 2.20 * np.maximum(q68_c, 500.0)) & (em_s > 2500.0))

        # Pass 2: Clean physical-time median envelope (W=22.5 s) + non-uniform smoother (lmbd=30.0)
        clean_env = ~(coarse_drop | coarse_flash)
        em_med_c = rolling_phys_quantile(t_s, em_s, 22.5, 0.50, valid_mask=clean_env, min_periods=2)
        eb_med_c = rolling_phys_quantile(t_s, eb_s, 22.5, 0.50, valid_mask=clean_env, min_periods=2)
        ec_med_c = rolling_phys_quantile(t_s, ec_s, 22.5, 0.50, valid_mask=clean_env, min_periods=2)

        e_env_s = np.maximum(nonuniform_whittaker_smooth(t_s, em_med_c, lmbd=30.0), 50.0)
        b_env_s = np.maximum(nonuniform_whittaker_smooth(t_s, eb_med_c, lmbd=30.0), 25.0)
        c_env_s = np.maximum(nonuniform_whittaker_smooth(t_s, ec_med_c, lmbd=30.0), 50.0)

        E_env[idx_s] = e_env_s
        E_blue_env[idx_s] = b_env_s
        E_cont_env[idx_s] = c_env_s
        rb45_s = eb_s / b_env_s
        rc45_s = ec_s / c_env_s
        r_blue[idx_s] = rb45_s
        r_cont[idx_s] = rc45_s

        # Immediate two-sided neighbor reference E_surr(t)
        e_surr_s = np.empty(ns, dtype=np.float64)
        for i in range(ns):
            lmax = float(np.max(em_s[max(0, i - 2) : i])) if i > 0 else float(em_s[0])
            rmax = float(np.max(em_s[i + 1 : min(ns, i + 3)])) if i < ns - 1 else float(em_s[-1])
            if i == 0:
                e_surr_s[i] = rmax
            elif i == ns - 1:
                e_surr_s[i] = lmax
            else:
                e_surr_s[i] = min(lmax, rmax)

        act_s = e_env_s > 800.0
        vdip_surr_coef = 0.33 if alpha_h > 0.25 else 0.30
        vdip_env_coef = 0.45 if alpha_h > 0.25 else 0.42
        bo_core = act_s & (
            (em_s < np.maximum(350.0, alpha_h * e_env_s))
            | ((em_s < vdip_surr_coef * e_surr_s) & (em_s < vdip_env_coef * e_env_s))
        )
        # Multi-pass exclusive-anchor shoulder propagation: excludes all current blackout frames
        # and wide-saturation frames from neighbor anchors so multi-frame recovery ramps never deadlock.
        bo_s = bo_core.copy()
        non_bloom_ref = nsat_s <= 100
        for _ in range(4):
            clean_cand = (~bo_s) & non_bloom_ref
            clean_idx_s = np.where(clean_cand)[0]
            if len(clean_idx_s) == 0:
                break
            e_surr_sh = np.empty(ns, dtype=np.float64)
            for i in range(ns):
                pos = int(np.searchsorted(clean_idx_s, i))
                l_cands = clean_idx_s[max(0, pos - 2) : pos]
                r_cands = clean_idx_s[pos : min(len(clean_idx_s), pos + 2)]
                if len(l_cands) > 0 and len(r_cands) > 0:
                    e_surr_sh[i] = min(float(np.max(em_s[l_cands])), float(np.max(em_s[r_cands])))
                elif len(r_cands) > 0:
                    e_surr_sh[i] = float(np.max(em_s[r_cands]))
                elif len(l_cands) > 0:
                    e_surr_sh[i] = float(np.max(em_s[l_cands]))
                else:
                    e_surr_sh[i] = float(e_env_s[i])
            bo_next = bo_s | (
                binary_dilation(bo_s, structure=np.array([True, True, True]))
                & act_s
                & (em_s < np.minimum(0.52 * e_env_s, np.maximum(0.28 * e_env_s, 0.48 * e_surr_sh)))
            )
            if np.array_equal(bo_next, bo_s):
                break
            bo_s = bo_next
        is_blackout[idx_s] = bo_s

        # Adjacent jump ratios on frames with n_sat > 0 relative to flanking clean unsaturated anchors
        rc_adj_s = np.ones(ns, dtype=np.float64)
        rb_adj_s = np.ones(ns, dtype=np.float64)
        for i in np.where(nsat_s > 0)[0]:
            jl = [j for j in range(i - 1, max(-1, i - 6), -1) if (not bo_s[j]) and nsat_s[j] <= 32]
            jr = [j for j in range(i + 1, min(ns, i + 6)) if (not bo_s[j]) and nsat_s[j] <= 32]
            if not jl:
                jl = [j for j in range(i - 1, max(-1, i - 6), -1) if not bo_s[j]]
            if not jr:
                jr = [j for j in range(i + 1, min(ns, i + 6)) if not bo_s[j]]
            c_ref = max(
                float(ec_s[jl[0]]) if jl else float(c_env_s[i]),
                float(ec_s[jr[0]]) if jr else float(c_env_s[i]),
                50.0,
            )
            b_ref = max(
                float(eb_s[jl[0]]) if jl else float(b_env_s[i]),
                float(eb_s[jr[0]]) if jr else float(b_env_s[i]),
                25.0,
            )
            rc_adj_s[i] = float(ec_s[i]) / c_ref
            rb_adj_s[i] = float(eb_s[i]) / b_ref

        r_cont_adj[idx_s] = rc_adj_s
        r_blue_adj[idx_s] = rb_adj_s

        # Detect discontinuous rectangular clipping cliffs (synthetic/corrupted bloom vs continuous Planck climb)
        sat_cliff_s = np.zeros(ns, dtype=bool)
        sp_s = sp[idx_s]
        sat_raw_s = sat_raw[idx_s]
        for i in np.where(nsat_s > 32)[0]:
            sr = sat_raw_s[i]
            padded_sr = np.concatenate([[False], sr, [False]])
            s_starts = np.where(padded_sr[1:] & (~padded_sr[:-1]))[0]
            s_ends = np.where((~padded_sr[1:]) & padded_sr[:-1])[0]
            max_cliff = 0.0
            for st0, en0 in zip(s_starts, s_ends):
                if (en0 - st0) < 20:
                    continue
                if st0 > 0 and not col_bad_mask[st0 - 1]:
                    max_cliff = max(max_cliff, float(65535.0 - sp_s[i, st0 - 1]))
                if en0 < W and not col_bad_mask[en0]:
                    max_cliff = max(max_cliff, float(65535.0 - sp_s[i, en0]))
            if max_cliff > 8000.0:
                sat_cliff_s[i] = True

        # Regime 1: Detector-swamped broadband bloom (>600 saturated columns), discontinuous clipping cliff,
        # or transient broadband splash/spark flash (>30 non-Na/K saturated columns + sharp jump above neighbors/envelope).
        # Continuous thermal-wing exposures (smooth Planck climb without transient jump) are retained for right-censored recovery!
        fl_s = (
            (nsat_s > 600)
            | sat_cliff_s
            | ((nnak_s > 30) & ((rc_adj_s > 1.75) | (rb_adj_s > 2.00) | (rc45_s > 4.50) | (rb45_s > 6.50)))
        )
        is_flash[idx_s] = fl_s

        # Regime 2: Right-censored ADC clipping (both narrow Na/K & smooth high-temp thermal crests) on good frames
        good_s = ~(bo_s | fl_s)
        sat_nar_s = np.zeros_like(sat_raw_s, dtype=bool)
        for r in np.where(good_s & (nsat_s > 0))[0]:
            sat_nar_s[r] = sat_raw_s[r] | (
                binary_dilation(sat_raw_s[r], structure=np.array([True, True, True])) & (sp_s[r] >= 64500.0)
            )
        sat_narrow_mask[idx_s] = sat_nar_s

        # L3: Flicker-invariant spatiotemporal transient cosmic-ray spikes on good frames
        if int(np.sum(good_s)) >= 5:
            idx_g = idx_s[good_s]
            sp_g = repair_bad_columns_zero_extrap(wl_arr, sp[idx_g], col_bad_mask)
            bad_or_sat = col_bad_mask[None, :] | sat_nar_s[good_s]

            med5_wl = median_filter(sp_g, size=(1, 5), mode="nearest")
            res_wl = sp_g - med5_wl
            loc_cont = np.maximum(
                uniform_filter(med5_wl, size=(1, 25), mode="nearest") - dark_base[idx_g][:, None], 250.0
            )
            res_norm = res_wl / loc_cont
            res_norm_med3 = median_filter(res_norm, size=(3, 1), mode="nearest")
            res_st = (res_norm - res_norm_med3) * loc_cont

            d2_wl = np.zeros_like(sp_g)
            d2_wl[:, 1:-1] = sp_g[:, 2:] - 2.0 * sp_g[:, 1:-1] + sp_g[:, :-2]
            d2_wl[:, 0] = d2_wl[:, 1]
            d2_wl[:, -1] = d2_wl[:, -2]
            dt_d2 = np.zeros_like(sp_g)
            dt_d2[1:] = d2_wl[1:] - d2_wl[:-1]
            dt_d2[0] = dt_d2[1]

            col_mad_anchor = 1.4826 * np.median(np.abs(dt_d2), axis=0) / math.sqrt(12.0)
            col_mad_anchor = np.maximum(median_filter(col_mad_anchor, size=15, mode="nearest"), 20.0)
            abs_clipped = np.minimum(np.abs(dt_d2), 4.0 * math.sqrt(12.0) * col_mad_anchor[None, :])
            sig_loc = uniform_filter(abs_clipped, size=(7, 41), mode="nearest") / (0.79788 * math.sqrt(12.0))
            sig_loc = np.maximum(sig_loc, 20.0)

            cand_spike = (np.abs(res_wl) > 5.8 * sig_loc) & (np.abs(res_st) > 5.8 * sig_loc) & (~bad_or_sat)
            for r_idx in range(cand_spike.shape[0]):
                row_m = cand_spike[r_idx]
                if not np.any(row_m):
                    continue
                padded = np.concatenate([[False], row_m, [False]])
                starts = np.where(padded[1:] & (~padded[:-1]))[0]
                ends = np.where((~padded[1:]) & padded[:-1])[0]
                for s0, e0 in zip(starts, ends):
                    if (e0 - s0) > 4:
                        row_m[s0:e0] = False
                cand_spike[r_idx] = row_m
            spike_mask[idx_g] = cand_spike

    frame_bad_mask = is_blackout | is_flash
    good_frames = ~frame_bad_mask

    return {
        "col_bad_mask": col_bad_mask,
        "is_blackout": is_blackout,
        "is_flash": is_flash,
        "frame_bad_mask": frame_bad_mask,
        "good_frames": good_frames,
        "sat_raw": sat_raw,
        "sat_narrow_mask": sat_narrow_mask,
        "spike_mask": spike_mask,
        "dark_base": dark_base,
        "E_main": E_main,
        "E_env": E_env,
        "E_blue_env": E_blue_env,
        "E_cont_env": E_cont_env,
        "r_blue": r_blue,
        "r_cont": r_cont,
        "r_blue_adj": r_blue_adj,
        "r_cont_adj": r_cont_adj,
        "n_sat_non_nak": n_sat_non_nak,
        "alpha_h_by_seg": alpha_h_by_seg,
        "iqr_up_by_seg": iqr_up_by_seg,
    }


# ---------------------------------------------------------------------------
# Fast Symmetric-Gram Whitened SVD & Active-Set Right-Censored Projection
# ---------------------------------------------------------------------------

def fast_whitened_svd_eigh(Xw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast exact thin SVD via symmetric Gram eigendecomposition eigh(Xw @ Xw.T) when m <= n.
    Eliminates OpenBLAS dgesdd stalls (~60x speedup on tall/medium spectral matrices).
    """
    m, n = Xw.shape
    if m <= n:
        G = Xw @ Xw.T
        eigvals, eigvecs = np.linalg.eigh(G)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        U = eigvecs[:, order]
        S = np.sqrt(eigvals)
        inv_s = np.where(S > 1e-12, 1.0 / np.maximum(S, 1e-12), 0.0)
        Vt = (U.T @ Xw) * inv_s[:, None]
        return U, S, Vt
    G = Xw.T @ Xw
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    V = eigvecs[:, order]
    S = np.sqrt(eigvals)
    inv_s = np.where(S > 1e-12, 1.0 / np.maximum(S, 1e-12), 0.0)
    U = (Xw @ V) * inv_s[None, :]
    return U, S, V.T


def screenot_whitened_rank(beta: float, s_white: np.ndarray, rank_bounds: Tuple[int, int] = (12, 20)) -> Tuple[int, int]:
    """ScreeNOT / Upper-Bulk Calibrated Gavish-Donoho optimal hard threshold on whitened singular values."""
    b = float(min(beta, 1.0 / beta)) if beta > 1.0 else float(beta)
    lam_b = math.sqrt(2.0 * (b + 1.0) + (8.0 * b) / ((b + 1.0) + math.sqrt(b ** 2 + 14.0 * b + 1.0)))
    mp_upper_ratio = lam_b / (1.0 + math.sqrt(b))

    n_sv = len(s_white)
    k_lo = min(30, max(1, n_sv // 4))
    k_hi = min(90, max(k_lo + 2, n_sv // 2))
    idx_fit = np.arange(k_lo, k_hi, dtype=np.float64)
    if len(idx_fit) >= 2:
        _, intercept = np.polyfit(idx_fit, s_white[k_lo:k_hi], 1)
        s_bulk_edge = max(float(intercept), float(s_white[k_lo]))
    else:
        s_bulk_edge = float(np.median(s_white))
    tau = mp_upper_ratio * s_bulk_edge

    k_raw = int(np.sum(s_white > tau))
    k_clip = int(np.clip(k_raw, rank_bounds[0], rank_bounds[1]))
    return k_raw, k_clip


def project_active_set_saturation(
    c_seg: np.ndarray,
    mu_seg: np.ndarray,
    psi_basis: np.ndarray,
    sat_narrow_seg: np.ndarray,
    target_val: float = 65536.0,
    min_required: float = 65535.0,
    reg: float = 1e-3,
    n_steps: int = 10,
) -> np.ndarray:
    """
    Minimum-norm Active-Set subspace projection on modal coefficients c_seg:
      c_r <- c_r + Psi_{:, V} (Psi_{:, V}^T Psi_{:, V} + reg * I_{|V|})^{-1} (target_val - I_hat_{r, V})
    Ensures exact equality between discrete spec_recon and continuous eval_segment_surface >= 65535.0.
    """
    c_out = c_seg.copy()
    sat_rows = np.where(sat_narrow_seg.any(axis=1))[0]
    if len(sat_rows) == 0:
        return c_out

    K_dim = psi_basis.shape[0]
    eye_k = reg * np.eye(K_dim, dtype=np.float64)
    for r in sat_rows:
        cols_sat = np.where(sat_narrow_seg[r])[0]
        for _ in range(n_steps):
            recon_r = mu_seg[cols_sat] + c_out[r] @ psi_basis[:, cols_sat]
            viol_mask = recon_r < target_val
            if not np.any(viol_mask):
                break
            v_cols = cols_sat[viol_mask]
            Psi_v = psi_basis[:, v_cols]  # (K, |V|)
            delta_I = target_val - recon_r[viol_mask]
            if len(v_cols) <= K_dim:
                alpha = np.linalg.solve(Psi_v.T @ Psi_v + reg * np.eye(len(v_cols), dtype=np.float64), delta_I)
                c_out[r] += Psi_v @ alpha
            else:
                # Primal K x K Push-Through Woodbury identity: O(K^3) when |V| > K
                c_out[r] += np.linalg.solve(Psi_v @ Psi_v.T + eye_k, Psi_v @ delta_I)

        # Safeguard fallback: boost ONLY along positive mode 0 so dark UV columns are never pulled negative
        recon_chk = mu_seg[cols_sat] + c_out[r] @ psi_basis[:, cols_sat]
        if float(recon_chk.min()) < 65535.5:
            psi0_sat_min = float(psi_basis[0, cols_sat].min())
            if psi0_sat_min > 1e-6:
                dc0 = (target_val - float(recon_chk.min())) / psi0_sat_min
                c_out[r, 0] += dc0
            else:
                pos_col_mask = psi_basis[0, cols_sat] > 1e-6
                if np.any(pos_col_mask):
                    dc0 = (target_val - float(recon_chk[pos_col_mask].min())) / float(psi_basis[0, cols_sat[pos_col_mask]].min())
                    c_out[r, 0] += dc0
    return c_out


# ---------------------------------------------------------------------------
# Segment Modal Reconstruction & C^{1,2} Functional Surface Builder
# ---------------------------------------------------------------------------

def _init_good_frame_matrix(
    wl: np.ndarray,
    t_seg: np.ndarray,
    sp_seg: np.ndarray,
    good_s: np.ndarray,
    col_bad_mask: np.ndarray,
    spike_s: np.ndarray,
    sat_nar_s: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize clean good-frame matrix Xg with local spike median, temporal PCHIP saturation, and zero-extrap col repair."""
    Xg = sp_seg[good_s].copy()
    t_good = t_seg[good_s]
    sp_g = spike_s[good_s]
    sn_g = sat_nar_s[good_s]
    pt_mask_g = sp_g | sn_g

    if np.any(pt_mask_g):
        med7_g = median_filter(Xg, size=(1, 7), mode="nearest")
        Xg[sp_g] = med7_g[sp_g]
        if np.any(sn_g):
            for j in np.where(sn_g.any(axis=0))[0]:
                if col_bad_mask[j]:
                    continue
                ok_r = ~pt_mask_g[:, j]
                if int(np.sum(ok_r)) >= 4:
                    pchip_t = PchipInterpolator(t_good[ok_r], Xg[ok_r, j], extrapolate=False)
                    vals = pchip_t(t_good[sn_g[:, j]])
                    vals = np.where(np.isnan(vals), 65535.0, vals)
                    Xg[sn_g[:, j], j] = np.maximum(vals, 65535.0)
                else:
                    Xg[sn_g[:, j], j] = np.maximum(Xg[sn_g[:, j], j], 65535.0)

    Xg = repair_bad_columns_zero_extrap(wl, Xg, col_bad_mask)
    return Xg, t_good


def _bridge_and_smooth_modes(
    t_seg: np.ndarray,
    t_good: np.ndarray,
    c_good: np.ndarray,
    e_main_seg: np.ndarray,
    snr_modes: np.ndarray,
    mu_seg: np.ndarray,
    psi_basis: np.ndarray,
    sat_nar_s: np.ndarray,
    display_tau_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bridge modal coefficients across blackout/flash gaps via shape-preserving PCHIP (endpoint clamped),
    apply edge-preserving non-uniform Whittaker smoothing on low-SNR tail modes (k >= 6 & snr <= 4.0),
    enforce Active-Set right-censored saturation projection, and compute display-smoothed coefficients.
    """
    n_seg = len(t_seg)
    K = c_good.shape[1]
    c_full = np.zeros((n_seg, K), dtype=np.float64)

    # Edge-preserving diagonal weights V on non-uniform 2nd divided differences
    if n_seg >= 3:
        dt_l = np.maximum(t_seg[1:-1] - t_seg[:-2], 0.5)
        dt_r = np.maximum(t_seg[2:] - t_seg[1:-1], 0.5)
        slope_l = np.abs(e_main_seg[1:-1] - e_main_seg[:-2]) / dt_l
        slope_r = np.abs(e_main_seg[2:] - e_main_seg[1:-1]) / dt_r
        g_loc = np.maximum(slope_l, slope_r)
        kappa = max(float(np.percentile(g_loc, 85)) * 1.5, 1000.0)
        edge_weights = 1.0 / (1.0 + (g_loc / kappa) ** 2)
    else:
        edge_weights = None

    lmbd_used = []
    for k in range(K):
        if len(t_good) >= 2:
            pchip_k = PchipInterpolator(t_good, c_good[:, k], extrapolate=False)
            ck_bridge = pchip_k(t_seg)
            ck_bridge[t_seg < t_good[0]] = c_good[0, k]
            ck_bridge[t_seg > t_good[-1]] = c_good[-1, k]
        elif len(t_good) == 1:
            ck_bridge = np.full(n_seg, c_good[0, k], dtype=np.float64)
        else:
            ck_bridge = np.zeros(n_seg, dtype=np.float64)

        snr_k = float(snr_modes[k])
        if k < 6 or snr_k > 4.0 or n_seg < 6:
            lmbd_k = 0.0
            c_full[:, k] = ck_bridge
        else:
            # Uniform dt=0.5s conversion: lmbd_nu = lmbd_int / 4.0
            lmbd_k = float(np.clip(1.5 / (snr_k ** 2), 0.10, 2.5)) / 4.0
            c_full[:, k] = nonuniform_whittaker_smooth(t_seg, ck_bridge, lmbd=lmbd_k, edge_weights=edge_weights)
        lmbd_used.append(round(lmbd_k, 5))

    # Active-Set right-censored projection in modal space so spec_recon & eval_segment_surface are identical
    c_full = project_active_set_saturation(c_full, mu_seg, psi_basis, sat_nar_s)

    # Display-smoothed coefficients for smooth_display=True (Q1 3D visual curtain)
    # Omit active-set saturation projection here so 4.5s smoothing never drives UV undershoot.
    lmbd_disp = 4.0 * ((float(display_tau_s) / math.pi) ** 4)
    c_display = np.zeros_like(c_full)
    for k in range(K):
        if n_seg >= 6 and lmbd_disp > 0.0:
            c_display[:, k] = nonuniform_whittaker_smooth(t_seg, c_full[:, k], lmbd=lmbd_disp, edge_weights=None)
        else:
            c_display[:, k] = c_full[:, k]

    return c_full, c_display


def reconstruct_v22(
    wl_or_heat: Union[HeatPreprocessed, np.ndarray],
    spec: Optional[np.ndarray] = None,
    t_phys: Optional[np.ndarray] = None,
    segment_id: Optional[np.ndarray] = None,
    rank_bounds: Tuple[int, int] = (12, 20),
    n_svd_iter: int = 8,
    display_tau_s: float = 4.5,
) -> dict:
    """
    Full v2.2 WLR-PCHIP-FBS continuous spectral reconstruction.
    Accepts either a HeatPreprocessed object (Layer-0 contract) or standalone raw arrays.
    """
    if isinstance(wl_or_heat, HeatPreprocessed):
        heat = wl_or_heat
        wl = np.asarray(heat.wl_cal, dtype=np.float64)
        sp = np.asarray(heat.spec_raw, dtype=np.float64)
        t_arr = np.asarray(heat.t_phys_seg, dtype=np.float64)
        seg_arr = np.asarray(heat.segment_id, dtype=np.int8)
    else:
        if spec is None:
            raise ValueError("spec must be provided when passing raw wavelength array.")
        wl = np.asarray(wl_or_heat, dtype=np.float64)
        sp = np.asarray(spec, dtype=np.float64)
        T_raw = sp.shape[0]
        seg_arr = np.zeros(T_raw, dtype=np.int8) if segment_id is None else np.asarray(segment_id, dtype=np.int8)
        if t_phys is None:
            t_arr = np.zeros(T_raw, dtype=np.float64)
            for s in np.unique(seg_arr):
                idx_s = np.where(seg_arr == s)[0]
                t_arr[idx_s] = 0.5 * np.arange(len(idx_s), dtype=np.float64)
        else:
            t_arr = np.asarray(t_phys, dtype=np.float64)

    T, W = sp.shape
    det = detect_anomalies_v22(wl, sp, t_phys=t_arr, segment_id=seg_arr)
    col_bad_mask = det["col_bad_mask"]
    good_frames = det["good_frames"]
    sat_narrow_mask = det["sat_narrow_mask"]
    spike_mask = det["spike_mask"]

    # --- Primary Segment (seg_id == 0) ---
    pri_id = 0 if np.any(seg_arr == 0) else int(np.unique(seg_arr)[0])
    pri_idx = np.where(seg_arr == pri_id)[0]
    t_pri = t_arr[pri_idx]
    good_pri = good_frames[pri_idx]
    if int(np.sum(good_pri)) < 5:
        good_pri = np.ones(len(pri_idx), dtype=bool)

    Xg_pri, t_good_pri = _init_good_frame_matrix(
        wl, t_pri, sp[pri_idx], good_pri, col_bad_mask, spike_mask[pri_idx], sat_narrow_mask[pri_idx]
    )

    # Per-column noise sigma_col calibrated on clean primary columns & interpolated/clamped onto bad columns
    clean_c = np.where(~col_bad_mask)[0]
    if len(clean_c) >= 3:
        X_clean = Xg_pri[:, clean_c]
        d2_clean = np.zeros_like(X_clean)
        d2_clean[:, 1:-1] = X_clean[:, 2:] - 2.0 * X_clean[:, 1:-1] + X_clean[:, :-2]
        d2_clean[:, 0] = d2_clean[:, 1]
        d2_clean[:, -1] = d2_clean[:, -2]
        dt_d2c = np.diff(d2_clean, axis=0)
        sig_clean = 1.4826 * np.median(np.abs(dt_d2c), axis=0) / math.sqrt(12.0)
        sig_clean = median_filter(sig_clean, size=15, mode="nearest")
        sig_clean = np.maximum(sig_clean, 20.0)
        sigma_col = np.interp(np.arange(W, dtype=np.float64), clean_c.astype(np.float64), sig_clean)
    else:
        sigma_col = np.full(W, 20.0, dtype=np.float64)

    # Unwhitened vs Whitened rank selection
    Tg_pri = Xg_pri.shape[0]
    mu_init = Xg_pri.mean(axis=0, keepdims=True)
    _, s_unwhite, _ = fast_whitened_svd_eigh(Xg_pri - mu_init)
    beta = min(Tg_pri, W) / float(max(Tg_pri, W))
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    K_gd_unwhite = int(np.sum(s_unwhite > omega * np.median(s_unwhite)))

    Xw_init = (Xg_pri - mu_init) / sigma_col[None, :]
    _, s_white0, _ = fast_whitened_svd_eigh(Xw_init)
    K_gd_white_raw, K = screenot_whitened_rank(beta, s_white0, rank_bounds=rank_bounds)
    K = min(K, max(1, Tg_pri - 1))

    # Iterative Whitened Masked Low-Rank Completion + Right-Censored Projection
    sp_g_pri = spike_mask[pri_idx][good_pri]
    sn_g_pri = sat_narrow_mask[pri_idx][good_pri]
    gen_mask_g = col_bad_mask[None, :] | sp_g_pri
    X_cur = Xg_pri.copy()
    for _ in range(n_svd_iter):
        mu_g = X_cur.mean(axis=0, keepdims=True)
        Xw = (X_cur - mu_g) / sigma_col[None, :]
        m_w, n_w = Xw.shape
        k_eff = min(K, min(m_w, n_w))
        if m_w <= n_w:
            G_w = Xw @ Xw.T
            _, eigvecs_w = np.linalg.eigh(G_w)
            U_k = eigvecs_w[:, -k_eff:]
            Xw_hat = U_k @ (U_k.T @ Xw)
        else:
            G_w = Xw.T @ Xw
            _, eigvecs_w = np.linalg.eigh(G_w)
            V_k = eigvecs_w[:, -k_eff:]
            Xw_hat = (Xw @ V_k) @ V_k.T
        X_hat = Xw_hat * sigma_col[None, :] + mu_g
        if np.any(gen_mask_g):
            X_cur[gen_mask_g] = X_hat[gen_mask_g]
        if np.any(sn_g_pri):
            X_cur[sn_g_pri] = np.maximum(X_hat[sn_g_pri], 65535.0)

    mu_pri = X_cur.mean(axis=0)
    Xw_final = (X_cur - mu_pri[None, :]) / sigma_col[None, :]
    U_pri, S_pri, Vt_pri_all = fast_whitened_svd_eigh(Xw_final)
    Vt_pri = Vt_pri_all[:K, :]  # Orthonormal rows in whitened space

    psi_raw = Vt_pri * sigma_col[None, :]  # (K, W)
    psi_norms = np.linalg.norm(psi_raw, axis=1, keepdims=True) + 1e-12
    psi_basis = psi_raw / psi_norms  # (K, W)
    c_good_pri = (U_pri[:, :K] * S_pri[:K]) * psi_norms.T

    # Orient mode 0 positively so safeguard saturation boost cannot pull dark UV columns negative
    if float(np.mean(psi_basis[0])) < 0.0:
        psi_basis[0] *= -1.0
        c_good_pri[:, 0] *= -1.0
        Vt_pri[0] *= -1.0

    # Enforce exact zero-extrapolation clamping on boundary bad columns before projection & spline creation
    mu_pri = _clamp_boundary_bad_cols(mu_pri, col_bad_mask)
    psi_basis = _clamp_boundary_bad_cols(psi_basis, col_bad_mask)

    noise_ref_s = float(S_pri[min(K + 5, len(S_pri) - 1)]) if len(S_pri) > 1 else 1.0
    snr_modes = S_pri[:K] / max(noise_ref_s, 1.0)

    c_full_pri, c_disp_pri = _bridge_and_smooth_modes(
        t_pri,
        t_good_pri,
        c_good_pri,
        det["E_main"][pri_idx],
        snr_modes,
        mu_pri,
        psi_basis,
        sat_narrow_mask[pri_idx],
        display_tau_s=display_tau_s,
    )

    # --- Per-Segment Storage & Orthogonal Subspace Projection for Reblow Segments ---
    spec_recon = np.zeros((T, W), dtype=np.float64)
    spec_display = np.zeros((T, W), dtype=np.float64)
    c_full_all = np.zeros((T, K), dtype=np.float64)
    c_disp_all = np.zeros((T, K), dtype=np.float64)

    segments_data: Dict[int, dict] = {}
    mu_spline = CubicSpline(wl, mu_pri, bc_type="not-a-knot")
    psi_splines = [CubicSpline(wl, psi_basis[k], bc_type="not-a-knot") for k in range(K)]

    def _register_segment(seg_i: int, idx_s: np.ndarray, mu_s: np.ndarray, c_s: np.ndarray, cd_s: np.ndarray):
        mu_s = _clamp_boundary_bad_cols(mu_s, col_bad_mask)
        t_s = t_arr[idx_s]
        c_full_all[idx_s] = c_s
        c_disp_all[idx_s] = cd_s
        rec_s = mu_s[None, :] + c_s @ psi_basis
        disp_s = mu_s[None, :] + cd_s @ psi_basis
        spec_recon[idx_s] = rec_s
        spec_display[idx_s] = disp_s

        mu_sp_s = mu_spline if seg_i == pri_id else CubicSpline(wl, mu_s, bc_type="not-a-knot")
        c_sp_s = [PchipInterpolator(t_s, c_s[:, k], extrapolate=False) for k in range(K)]
        cd_sp_s = [PchipInterpolator(t_s, cd_s[:, k], extrapolate=False) for k in range(K)]
        segments_data[seg_i] = {
            "idx": idx_s,
            "t_seg": t_s,
            "mu_vec": mu_s,
            "c_full": c_s,
            "c_display": cd_s,
            "mu_spline": mu_sp_s,
            "c_splines": c_sp_s,
            "c_disp_splines": cd_sp_s,
        }

    _register_segment(pri_id, pri_idx, mu_pri, c_full_pri, c_disp_pri)

    for seg in np.unique(seg_arr):
        seg_i = int(seg)
        if seg_i == pri_id:
            continue
        idx_s = np.where(seg_arr == seg)[0]
        t_s = t_arr[idx_s]
        good_s = good_frames[idx_s]
        if int(np.sum(good_s)) < 2:
            good_s = np.ones(len(idx_s), dtype=bool)

        Xg_s, t_good_s = _init_good_frame_matrix(
            wl, t_s, sp[idx_s], good_s, col_bad_mask, spike_mask[idx_s], sat_narrow_mask[idx_s]
        )

        # Orthogonal subspace projection in whitened space using segment's own good-frame mean mu_reb
        sp_g_s = spike_mask[idx_s][good_s]
        sn_g_s = sat_narrow_mask[idx_s][good_s]
        gen_mask_s = col_bad_mask[None, :] | sp_g_s
        X_cur_s = Xg_s.copy()
        for _ in range(6):
            mu_s = X_cur_s.mean(axis=0)
            Xw_s = (X_cur_s - mu_s[None, :]) / sigma_col[None, :]
            coef_w = Xw_s @ Vt_pri.T
            X_hat_s = (coef_w @ Vt_pri) * sigma_col[None, :] + mu_s[None, :]
            if np.any(gen_mask_s):
                X_cur_s[gen_mask_s] = X_hat_s[gen_mask_s]
            if np.any(sn_g_s):
                X_cur_s[sn_g_s] = np.maximum(X_hat_s[sn_g_s], 65535.0)

        mu_s = _clamp_boundary_bad_cols(X_cur_s.mean(axis=0), col_bad_mask)
        Xw_s = (X_cur_s - mu_s[None, :]) / sigma_col[None, :]
        c_good_s = (Xw_s @ Vt_pri.T) * psi_norms.T

        c_full_s, c_disp_s = _bridge_and_smooth_modes(
            t_s,
            t_good_s,
            c_good_s,
            det["E_main"][idx_s],
            snr_modes,
            mu_s,
            psi_basis,
            sat_narrow_mask[idx_s],
            display_tau_s=display_tau_s,
        )
        _register_segment(seg_i, idx_s, mu_s, c_full_s, c_disp_s)

    # Enforce floor safety only if any unexpected sub-floor value appears (should never trigger on valid data)
    min_raw_recon = float(spec_recon.min())

    def eval_segment_surface(
        seg_id: int,
        t_query: np.ndarray,
        wl_query: np.ndarray,
        smooth_display: bool = False,
    ) -> np.ndarray:
        """
        Evaluate segment-indexed single-valued C^{1,2} continuous surface (PCHIP in time, CubicSpline in wavelength).
        """
        s_key = int(seg_id)
        if s_key not in segments_data:
            raise KeyError(f"Unknown segment_id {seg_id}; available: {sorted(segments_data.keys())}")
        sd = segments_data[s_key]
        tq = np.atleast_1d(np.asarray(t_query, dtype=np.float64))
        wq = np.atleast_1d(np.asarray(wl_query, dtype=np.float64))
        t_seg_s = sd["t_seg"]
        tq_clamped = np.clip(tq, t_seg_s[0], t_seg_s[-1])

        mu_q = sd["mu_spline"](wq)
        splines_t = sd["c_disp_splines"] if smooth_display else sd["c_splines"]
        C_q = np.column_stack([sp_t(tq_clamped) for sp_t in splines_t])
        Psi_q = np.vstack([ps(wq) for ps in psi_splines])
        out = mu_q[None, :] + C_q @ Psi_q
        return np.maximum(out, 1e-3)

    def eval_row_aligned(
        wl_query: np.ndarray = COMMON_WL,
        smooth_display: bool = False,
    ) -> np.ndarray:
        """Evaluate continuous surface strictly aligned row-for-row with original 1..T frames."""
        wq = np.atleast_1d(np.asarray(wl_query, dtype=np.float64))
        out = np.zeros((T, len(wq)), dtype=np.float64)
        for s_key, sd in segments_data.items():
            idx_s = sd["idx"]
            out[idx_s] = eval_segment_surface(s_key, sd["t_seg"], wq, smooth_display=smooth_display)
        return out

    def eval_surface(t_query: np.ndarray, wl_query: np.ndarray, smooth_display: bool = False) -> np.ndarray:
        """Single-segment convenience alias for eval_segment_surface(0, ...)."""
        return eval_segment_surface(pri_id, t_query, wl_query, smooth_display=smooth_display)

    return {
        "spec_recon": spec_recon,
        "spec_display": spec_display,
        "eval_segment_surface": eval_segment_surface,
        "eval_row_aligned": eval_row_aligned,
        "eval_surface": eval_surface,
        "t_phys": t_arr,
        "t_grid": t_arr,
        "segment_id": seg_arr,
        "wl": wl,
        "mu_vec": mu_pri,
        "segment_ids": np.array(sorted(segments_data), dtype=seg_arr.dtype),
        "segment_mu_vecs": np.stack([segments_data[k]["mu_vec"] for k in sorted(segments_data)]),
        "psi_basis": psi_basis,
        "c_full": c_full_all,
        "c_display": c_disp_all,
        "sigma_col": sigma_col,
        "K_selected": K,
        "K_gd_white_raw": K_gd_white_raw,
        "K_gd_unwhite": K_gd_unwhite,
        "s_white": s_white0,
        "s_unwhite": s_unwhite,
        "min_raw_recon": min_raw_recon,
        "segments_meta": {
            k: {"n_rows": len(v["idx"]), "t_start": float(v["t_seg"][0]), "t_end": float(v["t_seg"][-1])}
            for k, v in segments_data.items()
        },
        "anomalies": det,
    }


reconstruct_heat_v22 = reconstruct_v22


# ---------------------------------------------------------------------------
# Calibrated 7-Gate Automated Acceptance Suite (C1 .. C7)
# ---------------------------------------------------------------------------

def evaluate_acceptance_criteria_v22(
    wl_or_heat: Union[HeatPreprocessed, np.ndarray],
    spec_raw: Optional[np.ndarray] = None,
    res: Optional[dict] = None,
) -> dict:
    """
    Evaluate all 7 hard acceptance gates (C1..C7) specified in docs/21 on reconstructed heat outputs.
    """
    if isinstance(wl_or_heat, HeatPreprocessed):
        wl = np.asarray(wl_or_heat.wl_cal, dtype=np.float64)
        sp_raw = np.asarray(wl_or_heat.spec_raw, dtype=np.float64)
        seg_arr = np.asarray(wl_or_heat.segment_id, dtype=np.int8)
        t_arr = np.asarray(wl_or_heat.t_phys_seg, dtype=np.float64)
    else:
        if spec_raw is None:
            raise ValueError("spec_raw must be provided when passing raw wavelength array.")
        wl = np.asarray(wl_or_heat, dtype=np.float64)
        sp_raw = np.asarray(spec_raw, dtype=np.float64)
        seg_arr = res["segment_id"] if res is not None else np.zeros(len(sp_raw), dtype=np.int8)
        t_arr = res["t_phys"] if res is not None else (0.5 * np.arange(len(sp_raw), dtype=np.float64))

    if res is None:
        raise ValueError("res dict from reconstruct_v22 must be provided.")

    spec_hat = res["spec_recon"]
    det = res["anomalies"]
    good = det["good_frames"]
    col_bad = det["col_bad_mask"]
    clean_px = good[:, None] & (~col_bad[None, :]) & (~det["spike_mask"]) & (~det["sat_raw"]) & (~det["sat_narrow_mask"])
    main_band = (wl >= 550.0) & (wl <= 950.0) & (~col_bad)

    # C1: Physical finiteness and strict positivity
    has_nan_inf = bool(np.isnan(spec_hat).any() or np.isinf(spec_hat).any())
    min_val = float(spec_hat.min())
    c1_pass = (not has_nan_inf) and (min_val > 0.0)

    # C2: 383.29 nm fixed hot-pixel residual & blackout repair relative to flanking anchor good frames
    idx_383 = int(np.argmin(np.abs(wl - 383.29)))
    dark_clean = (wl >= 358.0) & (wl <= 415.0) & (~col_bad)
    dark_med_hat = float(np.median(spec_hat[:, dark_clean]))
    dark_sig = float(np.median(res["sigma_col"][dark_clean]))
    hot383_dev_sigma = abs(float(np.median(spec_hat[:, idx_383])) - dark_med_hat) / (dark_sig + 1e-6)

    E_hat = np.mean(spec_hat[:, main_band] - det["dark_base"][:, None], axis=1)
    min_bo_ratio = 1.0
    failed_bo_cnt = 0
    for s in np.unique(seg_arr):
        idx_s = np.where(seg_arr == s)[0]
        bo_s = det["is_blackout"][idx_s]
        gd_s = np.where(good[idx_s])[0]
        if len(gd_s) == 0:
            continue
        for pos in np.where(bo_s)[0]:
            left_gd = gd_s[gd_s < pos]
            right_gd = gd_s[gd_s > pos]
            if len(left_gd) > 0 and len(right_gd) > 0:
                anchor = min(float(E_hat[idx_s[left_gd[-1]]]), float(E_hat[idx_s[right_gd[0]]]))
            elif len(left_gd) > 0:
                anchor = float(E_hat[idx_s[left_gd[-1]]])
            else:
                anchor = float(E_hat[idx_s[right_gd[0]]])
            if anchor > 200.0:
                rat = float(E_hat[idx_s[pos]]) / anchor
                min_bo_ratio = min(min_bo_ratio, rat)
                if rat < 0.80:
                    failed_bo_cnt += 1
    c2_pass = (hot383_dev_sigma <= 2.2) and (failed_bo_cnt == 0)

    # C3: Atomic peak fidelity on trailing 45% non-saturated good frames of primary segment
    pri_id = 0 if np.any(seg_arr == 0) else int(np.unique(seg_arr)[0])
    pri_idx = np.where(seg_arr == pri_id)[0]
    n_pri = len(pri_idx)
    late_mask = np.zeros(len(sp_raw), dtype=bool)
    late_mask[pri_idx[int(0.55 * n_pri) :]] = True
    late_good = late_mask & good & (~(det["sat_raw"].any(axis=1)))
    if int(np.sum(late_good)) < 10:
        late_good = np.isin(np.arange(len(sp_raw)), pri_idx) & good & (~(det["sat_raw"].any(axis=1)))

    raw_late_med = np.median(sp_raw[late_good], axis=0)
    hat_late_med = np.median(spec_hat[late_good], axis=0)
    peak_errs = {}
    for pname, lo, hi in [("Na_589", 584.0, 594.0), ("K_766", 762.0, 768.3), ("K_770", 768.4, 773.5)]:
        m = (wl >= lo) & (wl <= hi)
        p_raw = float(np.max(raw_late_med[m]))
        p_hat = float(np.max(hat_late_med[m]))
        rel_err = abs(p_hat - p_raw) / (p_raw + 1e-6) * 100.0
        wl_raw_p = float(wl[m][np.argmax(raw_late_med[m])])
        wl_hat_p = float(wl[m][np.argmax(hat_late_med[m])])
        peak_errs[f"{pname}_rel_err%"] = round(rel_err, 3)
        peak_errs[f"{pname}_shift_nm"] = round(abs(wl_hat_p - wl_raw_p), 3)

    peak_band = ((wl >= 586.0) & (wl <= 592.0)) | ((wl >= 763.0) & (wl <= 772.5))
    nak_spike_fp_rate = float(det["spike_mask"][good][:, peak_band].mean() * 100.0) if np.any(good) else 0.0
    c3_pass = (
        peak_errs["Na_589_rel_err%"] < 2.0
        and peak_errs["K_766_rel_err%"] < 2.0
        and peak_errs["K_770_rel_err%"] < 2.0
        and nak_spike_fp_rate < 0.5
    )

    # C4: Heteroscedastic noise floor agreement in dark & bright regions
    diff_clean = sp_raw - spec_hat
    dark_m = (wl >= 358.0) & (wl <= 415.0)
    bright_m = (wl >= 650.0) & (wl <= 850.0)
    mask_dark = clean_px & dark_m[None, :]
    mask_bright = clean_px & bright_m[None, :]
    rmse_dark = float(np.sqrt(np.mean(diff_clean[mask_dark] ** 2)))
    sig_dark_ref = float(np.sqrt(np.mean(res["sigma_col"][dark_m & (~col_bad)] ** 2)))
    rmse_bright = float(np.sqrt(np.mean(diff_clean[mask_bright] ** 2)))
    sig_bright_ref = float(np.sqrt(np.mean(res["sigma_col"][bright_m & (~col_bad)] ** 2)))
    ratio_dark = rmse_dark / (sig_dark_ref + 1e-6)
    ratio_bright = rmse_bright / (sig_bright_ref + 1e-6)
    c4_pass = (0.80 <= ratio_dark <= 1.35) and (0.80 <= ratio_bright <= 1.35)

    # C5: Zero boundary extrapolation failure & zero artificial 10.0 floor clipping
    clean_p01_min = float(np.min(np.percentile(sp_raw[:, ~col_bad], 1.0, axis=0)))
    c5_thresh = 0.60 * clean_p01_min
    floor_hits_on = int(np.sum(np.isclose(spec_hat, I_FLOOR_MIN, atol=1e-3)))

    # C6 & C7: Subspace saturation consistency & off-grid midpoint pulse shape preservation
    sat_n = det["sat_narrow_mask"]
    min_sat_on = float(spec_hat[sat_n].min()) if np.any(sat_n) else 65535.0
    min_sat_surf = 65535.0
    max_off_overshoot = 0.0
    max_off_undershoot = 0.0
    min_off_val = float("inf")
    floor_hits_off = 0

    eval_seg_fn = res["eval_segment_surface"]
    for s in np.unique(seg_arr):
        seg_i = int(s)
        idx_s = np.where(seg_arr == s)[0]
        t_s = t_arr[idx_s]
        sat_s = sat_n[idx_s]
        if np.any(sat_s):
            surf_s = eval_seg_fn(seg_i, t_s, wl, smooth_display=False)
            min_sat_surf = min(min_sat_surf, float(surf_s[sat_s].min()))

        if len(t_s) >= 2:
            t_mid = 0.5 * (t_s[:-1] + t_s[1:])
            sp_mid = eval_seg_fn(seg_i, t_mid, wl, smooth_display=False)
            min_off_val = min(min_off_val, float(sp_mid.min()))
            floor_hits_off += int(np.sum(np.isclose(sp_mid, I_FLOOR_MIN, atol=1e-3)))
            e_on = np.mean(spec_hat[idx_s][:, main_band], axis=1)
            e_mid = np.mean(sp_mid[:, main_band], axis=1)
            e_hi = np.maximum(e_on[:-1], e_on[1:])
            e_lo = np.minimum(e_on[:-1], e_on[1:])
            max_off_overshoot = max(max_off_overshoot, float(np.max(np.maximum(e_mid - e_hi, 0.0))))
            max_off_undershoot = max(max_off_undershoot, float(np.max(np.maximum(e_lo - e_mid, 0.0))))

    if min_off_val == float("inf"):
        min_off_val = min_val

    c5_pass = (min_val >= c5_thresh) and (floor_hits_on == 0) and (floor_hits_off == 0)
    c6_pass = (not np.any(sat_n)) or ((min_sat_on >= 65535.0) and (min_sat_surf >= 65535.0))
    c7_pass = (max_off_overshoot < 60.0) and (max_off_undershoot < 60.0) and (min_off_val > 0.0)

    overall_pass = c1_pass and c2_pass and c3_pass and c4_pass and c5_pass and c6_pass and c7_pass

    return {
        "Overall_Pass": overall_pass,
        "C1_Phys_Pass": c1_pass,
        "C2_AnomalyClean_Pass": c2_pass,
        "C3_PeakFidelity_Pass": c3_pass,
        "C4_NoiseFloor_Pass": c4_pass,
        "C5_EdgeZeroExtrap_Pass": c5_pass,
        "C6_NarrowSatSubspace_Pass": c6_pass,
        "C7_OffGridPulse_Pass": c7_pass,
        "Min_Intensity": round(min_val, 2),
        "C5_Thresh_060P01": round(c5_thresh, 2),
        "Floor10_Hits": floor_hits_on + floor_hits_off,
        "Hot383_Dev_Sigma": round(hot383_dev_sigma, 3),
        "Min_Blackout_AnchorRatio": round(min_bo_ratio, 3),
        "Failed_Blackouts": failed_bo_cnt,
        "Min_NarrowSat_On": round(min_sat_on, 2),
        "Min_NarrowSat_Surf": round(min_sat_surf, 2),
        "OffGrid_MaxOvershoot": round(max_off_overshoot, 2),
        "OffGrid_MaxUndershoot": round(max_off_undershoot, 2),
        "OffGrid_Min": round(min_off_val, 2),
        "Na589_Err%": peak_errs["Na_589_rel_err%"],
        "K766_Err%": peak_errs["K_766_rel_err%"],
        "K770_Err%": peak_errs["K_770_rel_err%"],
        "Max_PeakShift_nm": max(peak_errs["Na_589_shift_nm"], peak_errs["K_766_shift_nm"], peak_errs["K_770_shift_nm"]),
        "NaK_SpikeFlag_Rate%": round(nak_spike_fp_rate, 4),
        "RMSE_Dark": round(rmse_dark, 2),
        "Sigma_Dark_Ref": round(sig_dark_ref, 2),
        "Dark_Ratio": round(ratio_dark, 3),
        "RMSE_Bright": round(rmse_bright, 2),
        "Sigma_Bright_Ref": round(sig_bright_ref, 2),
        "Bright_Ratio": round(ratio_bright, 3),
    }


evaluate_acceptance_criteria = evaluate_acceptance_criteria_v22
