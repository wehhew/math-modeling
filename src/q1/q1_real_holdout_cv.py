# -*- coding: utf-8 -*-
"""
Operator-Independent Real-Data 10-Heat Held-Out Masking Validation Suite (`src.q1.q1_real_holdout_cv`)
2026 APMCM Problem B — Question 1 Supplement (Zero Modification to Locked `q1_core_v22.py`).

Addresses Chief Judge Audit Item V-4 & Plan-Audit Refinements R-4 / R-5 / R-7:
  1. Zero-Circularity Raw ADC Pre-Screening:
     Selects held-out clean active-flame windows (6 contiguous frames) and 120 interior emission pixels
     per heat using ONLY raw 16-bit ADC `spec_raw` & `wl_cal` physical inequalities — ZERO calls to
     `q1_core_v21/v22` during mask selection!
  2. Dual Real-Data Holdout Regimes across all 10 Converter Heats (`Att01..Att10`):
     - Regime A (6-Frame Contiguous Blackout Holdout): Replaces 6 consecutive real active-blow frames
       with sensor dark baseline to measure real dynamic flame bridging RMSE & Na/K peak MAE%.
     - Regime B (120 Interior Real Flame Pixel Spike Holdout): Injects realistic cosmic/ADC impulses
       on 120 clean non-saturated (`< 65000` ADC counts) real flame pixels per heat.
  3. Fair Native Half-Step Continuous Overshoot Audit:
     Evaluates `M4_Cleaned_2D_BSpline` via its native cubic B-spline design matrix at `t_half`,
     eliminating the `0.0` linear-midpoint artifact while comparing directly with `M5_v21` and `M6_v22`.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline, CubicSpline, PchipInterpolator
from scipy.ndimage import median_filter

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.common.preprocess_core import EXPECTED_HEATS, SEED_DEFAULT, load_all_preprocessed
from src.q1.q1_benchmark_v21 import detect_anomalies_v21, method_m1_median_sg, method_m3_unwhitened_gd
from src.q1.q1_core_v21 import reconstruct_v21
from src.q1.q1_core_v22 import reconstruct_v22

REPO_ROOT = Path(__file__).resolve().parents[2]


def _prescreen_raw_clean_regions(
    wl: np.ndarray,
    spec_raw: np.ndarray,
    t_phys: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """
    100% Operator-Independent Raw 16-bit ADC Pre-Screener (ZERO calls to Q1 SVD/detectors!):
      - Excludes dead duplicate columns and static hot-pixel columns strictly from raw column statistics.
      - Identifies clean, non-saturated (`max < 65000` counts), steady active-flame frames in `[0.22 T, 0.82 T]`.
      - Deterministically selects the smoothest 6-frame contiguous holdout window (with 4-frame guard bands).
    """
    Y = np.asarray(spec_raw, dtype=np.float64)
    T, W = Y.shape

    # 1) Raw column hygiene: exclude duplicate dead cols & persistent hot pixels
    adj_span = np.max(np.abs(np.diff(Y, axis=1)), axis=0)
    dead_cols = np.zeros(W, dtype=bool)
    dead_cols[:-1] |= adj_span <= 1e-6
    dead_cols[:4] = True

    col_med = np.median(Y, axis=0)
    med5 = median_filter(col_med, size=5, mode="nearest")
    mad41 = 1.4826 * median_filter(np.abs(col_med - median_filter(col_med, size=41, mode="nearest")), size=41, mode="nearest") + 15.0
    hot_cols = np.abs(col_med - med5) > 6.0 * mad41

    em_col_mask = (wl >= 450.0) & (wl <= 980.0) & (~dead_cols) & (~hot_cols)
    dk_col_mask = (wl >= 350.0) & (wl <= 395.0) & (~dead_cols) & (~hot_cols)

    dk_frame = np.median(Y[:, dk_col_mask], axis=1)
    vis_mask = (wl >= 550.0) & (wl <= 950.0) & em_col_mask
    e_net = np.mean(np.maximum(Y[:, vis_mask] - dk_frame[:, None], 0.0), axis=1)

    # Raw shot+readout noise floor estimate from 2nd wavelength difference on non-atomic continuum
    nak_zone = ((wl >= 585.0) & (wl <= 594.0)) | ((wl >= 763.0) & (wl <= 774.0))
    cont_cols = np.where(em_col_mask & (~nak_zone))[0]
    d2_raw = Y[:, cont_cols[2:]] - 2.0 * Y[:, cont_cols[1:-1]] + Y[:, cont_cols[:-2]]
    sigma_shot_est = float(1.4826 * np.median(np.abs(d2_raw)) / math.sqrt(6.0))

    # 2) Raw frame physical admissibility in `[0.22 T_pri, 0.82 T_pri]`
    t_rel = (t_phys - float(t_phys[0])) / max(float(t_phys[-1] - t_phys[0]), 1.0)
    e_med_act = float(np.median(e_net[e_net > 300.0])) if np.any(e_net > 300.0) else float(np.median(e_net))
    e_thr = max(1200.0, 0.50 * e_med_act)

    max_em = np.max(Y[:, em_col_mask], axis=1)
    rel_jump = np.zeros(T, dtype=np.float64)
    rel_jump[1:] = np.abs(e_net[1:] - e_net[:-1]) / np.maximum(e_net[:-1], 200.0)

    # Spike-free check on continuum columns via raw 5-px spatial median
    med5_cont = median_filter(Y[:, cont_cols], size=(1, 5), mode="nearest")
    raw_spike_cnt = np.sum(np.abs(Y[:, cont_cols] - med5_cont) > max(6.5 * sigma_shot_est, 1200.0), axis=1)

    raw_clean_frame = (
        (t_rel >= 0.22)
        & (t_rel <= 0.82)
        & (e_net >= e_thr)
        & (max_em < 65000.0)
        & (rel_jump < 0.14)
        & (raw_spike_cnt <= 2)
    )

    # Fallback relaxation if a heavily attenuated heat (e.g. Att06) has lower raw net intensity
    if int(np.sum(raw_clean_frame)) < 40:
        raw_clean_frame = (
            (t_rel >= 0.18)
            & (t_rel <= 0.85)
            & (e_net >= max(450.0, 0.45 * e_med_act))
            & (max_em < 65000.0)
            & (rel_jump < 0.18)
            & (raw_spike_cnt <= 5)
        )

    # 3) Pick smoothest 14-frame contiguous clean span `[f0-4 .. f0+9]`, holding out interior 6 frames `[f0 .. f0+5]`
    best_f0 = T // 2
    best_rough = 1e18
    for f0 in range(12, T - 14):
        if np.all(raw_clean_frame[f0 - 4 : f0 + 10]):
            rough = float(np.mean(rel_jump[f0 - 2 : f0 + 8]))
            if rough < best_rough:
                best_rough = rough
                best_f0 = f0

    # If no full 14-frame span exists, pick window maximizing clean count & minimizing roughness
    if best_rough >= 1e17:
        for f0 in range(12, T - 14):
            if np.all((max_em[f0 : f0 + 6] < 65000.0) & (e_net[f0 : f0 + 6] >= max(400.0, 0.40 * e_med_act))):
                rough = float(np.mean(rel_jump[f0 : f0 + 6]))
                if rough < best_rough:
                    best_rough = rough
                    best_f0 = f0

    return raw_clean_frame, em_col_mask, int(best_f0), sigma_shot_est


def _method_m4_bspline_with_native_halfstep(
    wl: np.ndarray,
    spec: np.ndarray,
    t_phys: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate M4 2D Cubic B-Spline on both `t_phys` grid AND native `t_half` continuous midpoints (`R-4`)."""
    det = detect_anomalies_v21(wl, spec)
    good = det["good_frames"]
    T, _ = spec.shape
    t = np.asarray(t_phys, dtype=np.float64) - float(t_phys[0])
    t_half = 0.5 * (t[:-1] + t[1:])

    X = spec.copy()
    if np.any(det["col_bad_mask"]):
        cc = np.where(~det["col_bad_mask"])[0]
        bc = np.where(det["col_bad_mask"])[0]
        X[:, bc] = CubicSpline(wl[cc], X[:, cc], axis=1, extrapolate=True)(wl[bc])
    pt_m = det["spike_mask"] | det["sat_narrow_mask"]
    if np.any(pt_m):
        med5 = median_filter(X, size=(1, 5), mode="nearest")
        X[pt_m] = med5[pt_m]
    if np.any(~good):
        X[~good] = PchipInterpolator(t[good], X[good], axis=0, extrapolate=True)(t[~good])

    n_int_t = max(T // 4, 25)
    ik_t = np.unique(np.quantile(t, np.linspace(0.03, 0.97, n_int_t)))
    knots_t = np.concatenate([np.repeat(t[0], 4), ik_t, np.repeat(t[-1], 4)])
    Bt = BSpline.design_matrix(t, knots_t, 3).toarray()
    Bt_half = BSpline.design_matrix(t_half, knots_t, 3).toarray()
    Coef_t = np.linalg.lstsq(Bt, X, rcond=1e-6)[0]

    ik_w = np.linspace(wl[2], wl[-3], 260)
    knots_w = np.concatenate([np.repeat(wl[0], 4), ik_w, np.repeat(wl[-1], 4)])
    Bw = BSpline.design_matrix(wl, knots_w, 3).toarray()
    Pw_T = (Bw @ np.linalg.pinv(Bw)).T

    hat_grid = np.maximum((Bt @ Coef_t) @ Pw_T, 10.0)
    hat_half = np.maximum((Bt_half @ Coef_t) @ Pw_T, 10.0)
    return hat_grid, hat_half


def _halfstep_band_overshoot(wl: np.ndarray, hat_grid: np.ndarray, surf_half: np.ndarray) -> float:
    """Compute band-averaged (`550..950 nm`) off-grid half-step envelope overshoot (same metric as C7)."""
    mb = (wl >= 550.0) & (wl <= 950.0)
    g_b = np.mean(hat_grid[:, mb], axis=1)
    h_b = np.mean(surf_half[:, mb], axis=1)
    lo_e = np.minimum(g_b[:-1], g_b[1:])
    hi_e = np.maximum(g_b[:-1], g_b[1:])
    return float(np.max(np.maximum(0.0, np.maximum(h_b - hi_e, lo_e - h_b))))


def _nak_peak_mae_pct(wl: np.ndarray, y_true: np.ndarray, y_hat: np.ndarray) -> float:
    na_m = (wl >= 588.0) & (wl <= 590.8)
    k1_m = (wl >= 765.2) & (wl <= 767.8)
    p_na_t = np.max(y_true[:, na_m], axis=1)
    p_na_h = np.max(y_hat[:, na_m], axis=1)
    p_k1_t = np.max(y_true[:, k1_m], axis=1)
    p_k1_h = np.max(y_hat[:, k1_m], axis=1)
    e_na = float(np.mean(np.abs(p_na_h - p_na_t) / np.maximum(p_na_t, 500.0)) * 100.0)
    e_k1 = float(np.mean(np.abs(p_k1_h - p_k1_t) / np.maximum(p_k1_t, 500.0)) * 100.0)
    return 0.5 * (e_na + e_k1)


def run_real_data_holdout_cv(out_dir: Path | str | None = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.perf_counter()
    out_root = Path(out_dir) if out_dir is not None else (REPO_ROOT / "results" / "q1_v22")
    out_root.mkdir(parents=True, exist_ok=True)

    heats = load_all_preprocessed(verify_sha256=False)
    tags = sorted(EXPECTED_HEATS.keys())

    per_heat_rows: List[Dict[str, Any]] = []
    method_acc: Dict[str, Dict[str, List[float]]] = {
        m: {"px_rmse": [], "blk_rmse": [], "blk_nak_pct": [], "half_ov": []}
        for m in ("M1_2D_Median_SG", "M3_Unwhitened_GD_SVD", "M4_Cleaned_2D_BSpline", "M5_v21_WLR_WE_FBS", "M6_Proposed_v22_WLR_PCHIP_FBS")
    }

    for h_idx, tag in enumerate(tags):
        rng = np.random.default_rng(SEED_DEFAULT + h_idx)
        h = heats[tag]
        pri = h.primary_slice
        wl = np.asarray(h.wl_cal, dtype=np.float64)
        Y_orig = np.asarray(h.spec_raw[pri], dtype=np.float64)
        tp = np.asarray(h.t_phys_seg[pri], dtype=np.float64)
        tp_rel = tp - float(tp[0])
        t_half = 0.5 * (tp_rel[:-1] + tp_rel[1:])

        clean_f_mask, em_col_mask, f0_blk, sig_shot = _prescreen_raw_clean_regions(wl, Y_orig, tp_rel)
        em_cols = np.where(em_col_mask)[0]
        blk_sl = slice(f0_blk, f0_blk + 6)

        # Sample 120 clean interior pixels WITHOUT replacement outside `[f0_blk - 5 .. f0_blk + 11]`
        valid_px_frames = np.where(clean_f_mask)[0]
        valid_px_frames = valid_px_frames[(valid_px_frames < f0_blk - 5) | (valid_px_frames > f0_blk + 11)]
        if len(valid_px_frames) < 10:
            valid_px_frames = np.setdiff1d(np.arange(20, len(tp_rel) - 20), np.arange(f0_blk - 4, f0_blk + 10))

        n_cand_pairs = len(valid_px_frames) * len(em_cols)
        flat_picks = rng.choice(n_cand_pairs, size=120, replace=False)
        pf = valid_px_frames[flat_picks // len(em_cols)]
        pc = em_cols[flat_picks % len(em_cols)]

        Y_masked = Y_orig.copy()
        dk_fill = float(np.median(Y_orig[:, (wl >= 350.0) & (wl <= 395.0)]))
        Y_masked[blk_sl, :] = dk_fill
        Y_masked[pf, pc] = np.minimum(65535.0, Y_orig[pf, pc] + rng.uniform(9000.0, 24000.0, size=120))

        # Run competitors on identical masked real spectrum
        r1 = method_m1_median_sg(Y_masked)
        hat1 = r1[0] if isinstance(r1, tuple) else r1
        hat3, _ = method_m3_unwhitened_gd(wl, Y_masked)
        hat4, half4 = _method_m4_bspline_with_native_halfstep(wl, Y_masked, tp_rel)
        r5 = reconstruct_v21(wl, Y_masked, dt=0.5)
        hat5 = r5["spec_recon"]
        t_half_v21 = 0.5 * np.arange(len(tp_rel) - 1, dtype=np.float64) + 0.25
        half5 = r5["eval_surface"](t_half_v21, wl)
        r6 = reconstruct_v22(wl, Y_masked, t_phys=tp_rel)
        hat6 = r6["spec_recon"]
        half6 = r6["eval_segment_surface"](0, t_half, wl, smooth_display=False)

        preds = {
            "M1_2D_Median_SG": (hat1, None),
            "M3_Unwhitened_GD_SVD": (hat3, PchipInterpolator(tp_rel, hat3, axis=0)(t_half)),
            "M4_Cleaned_2D_BSpline": (hat4, half4),
            "M5_v21_WLR_WE_FBS": (hat5, half5),
            "M6_Proposed_v22_WLR_PCHIP_FBS": (hat6, half6),
        }

        Y_blk_true = Y_orig[blk_sl][:, em_cols]
        y_px_true = Y_orig[pf, pc]

        for m_name, (h_grid, h_half) in preds.items():
            px_r = float(np.sqrt(np.mean((h_grid[pf, pc] - y_px_true) ** 2)))
            bk_r = float(np.sqrt(np.mean((h_grid[blk_sl][:, em_cols] - Y_blk_true) ** 2)))
            bk_nak = _nak_peak_mae_pct(wl, Y_orig[blk_sl], h_grid[blk_sl])
            method_acc[m_name]["px_rmse"].append(px_r)
            method_acc[m_name]["blk_rmse"].append(bk_r)
            method_acc[m_name]["blk_nak_pct"].append(bk_nak)
            if h_half is not None:
                method_acc[m_name]["half_ov"].append(_halfstep_band_overshoot(wl, h_grid, h_half))

        per_heat_rows.append({
            "Tag": tag,
            "Group": h.group,
            "Holdout_Block_StartFrame": int(f0_blk),
            "Holdout_Block_Span_s": round(float(tp_rel[f0_blk + 5] - tp_rel[f0_blk]), 2),
            "Raw_NoiseFloor_ADC": round(sig_shot, 2),
            "M1_Pixel_RMSE": round(method_acc["M1_2D_Median_SG"]["px_rmse"][-1], 2),
            "M4_BSpline_Pixel_RMSE": round(method_acc["M4_Cleaned_2D_BSpline"]["px_rmse"][-1], 2),
            "M6_Proposed_Pixel_RMSE": round(method_acc["M6_Proposed_v22_WLR_PCHIP_FBS"]["px_rmse"][-1], 2),
            "M1_Block6F_RMSE": round(method_acc["M1_2D_Median_SG"]["blk_rmse"][-1], 2),
            "M4_BSpline_Block6F_RMSE": round(method_acc["M4_Cleaned_2D_BSpline"]["blk_rmse"][-1], 2),
            "M6_Proposed_Block6F_RMSE": round(method_acc["M6_Proposed_v22_WLR_PCHIP_FBS"]["blk_rmse"][-1], 2),
            "M6_Block6F_NaK_MAE_Pct": round(method_acc["M6_Proposed_v22_WLR_PCHIP_FBS"]["blk_nak_pct"][-1], 3),
        })

    df_cv = pd.DataFrame(per_heat_rows)
    sum_rows = []
    notes_map = {
        "M1_2D_Median_SG": "Discrete grid filter only (no native continuous off-grid operator)",
        "M3_Unwhitened_GD_SVD": "Unwhitened SVD + PCHIP off-grid evaluation (over-ranks heteroscedastic bright bands)",
        "M4_Cleaned_2D_BSpline": "2D cubic B-spline evaluated via native BSpline design matrix at t_half",
        "M5_v21_WLR_WE_FBS": "Whittaker-CubicSpline surface (temporal ringing overshoot near step edges)",
        "M6_Proposed_v22_WLR_PCHIP_FBS": "Whitened low-rank + shape-preserving PCHIP-CubicSpline surface (16-bit raw ADC counts)",
    }
    for m_name, d_m in method_acc.items():
        ov_str = "-" if not d_m["half_ov"] else f"{float(np.mean(d_m['half_ov'])):.2f}"
        ov_max_str = "-" if not d_m["half_ov"] else f"{float(np.max(d_m['half_ov'])):.2f}"
        sum_rows.append({
            "Method": m_name,
            "Mean_120Px_RealHoldout_RMSE": round(float(np.mean(d_m["px_rmse"])), 2),
            "Mean_6Frame_BlackoutHoldout_RMSE": round(float(np.mean(d_m["blk_rmse"])), 2),
            "Mean_6Frame_NaK_Peak_MAE_Pct": round(float(np.mean(d_m["blk_nak_pct"])), 3),
            "Native_HalfStep_MeanOvershoot_ADC": ov_str,
            "Native_HalfStep_MaxOvershoot_ADC": ov_max_str,
            "Operator_Note": notes_map[m_name],
        })
    df_sum = pd.DataFrame(sum_rows)

    df_cv.to_csv(out_root / "q1_v22_real_data_holdout_cv.csv", index=False, encoding="utf-8-sig")
    df_sum.to_csv(out_root / "q1_v22_real_holdout_summary.csv", index=False, encoding="utf-8-sig")
    print(f"[Q1 Real Holdout CV] Done in {time.perf_counter()-t0:.1f}s")
    print(df_sum.to_string(index=False))
    return df_cv, df_sum


if __name__ == "__main__":
    run_real_data_holdout_cv()
