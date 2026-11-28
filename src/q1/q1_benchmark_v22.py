"""
End-to-End Synthetic & Non-Low-Rank Physical Blind Benchmarks + v2.1 vs v2.2 Summary for Question 1

Produces three committed validation tables in `results/q1_v22/`:
  1) `q1_v22_blind_benchmark_comparison.csv`:
     Semi-synthetic 4-anomaly blind benchmark (`seed=2026`) comparing M1..M5, same-mask ablation `M5b_v21_SameMask_v22Det`,
     and `M6_Proposed_v22_WLR_PCHIP_FBS`.
  2) `q1_v22_nonlowrank_physical_benchmark.csv`:
     Full-rank (`rank(sv > 1) = 63`) physical radiative-transfer benchmark synthesized directly from time-varying
     Planck blackbody radiation, CCD quantum efficiency, turbulent Mie scattering, 90 spatiotemporal slag-fume eddies,
     and Doppler/Stark-broadened Voigt-like Na/K doublets (zero SVD used in ground-truth generation).
  3) `q1_v22_vs_v21_summary.csv`:
     Side-by-side v2.1 -> v2.2 acceptance metrics across all 10 official converter heats.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.common.preprocess_core import SEED_DEFAULT, load_all_preprocessed
import src.q1.q1_core_v21 as q1_mod_v21
from src.q1.q1_benchmark_v21 import (
    method_m1_median_sg,
    method_m2_v1_hampel_spline,
    method_m3_unwhitened_gd,
    method_m4_cleaned_2d_bspline,
)
from src.q1.q1_core_v21 import reconstruct_v21
from src.q1.q1_core_v22 import detect_anomalies_v22, reconstruct_v22
from src.q1.q1_reconstruct_all_v22 import resolve_q1_v22_out_dir


def _f1_stats(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(np.sum(gt & pred))
    fp = int(np.sum((~gt) & pred))
    fn = int(np.sum(gt & (~pred)))
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1 = 2.0 * prec * rec / (prec + rec + 1e-9)
    return round(prec * 100.0, 2), round(rec * 100.0, 2), round(f1 * 100.0, 2)


def _unwrap_hat(res) -> np.ndarray:
    return res[0] if isinstance(res, tuple) else res


def _reconstruct_v21_with_fixed_det(wl: np.ndarray, y_corrupt: np.ndarray, det_v22: dict) -> dict:
    """Run v2.1 reconstruction operator while supplying v2.2's exact anomaly masks for fair operator ablation."""
    orig_det_fn = q1_mod_v21.detect_anomalies_v21
    det_compat = {
        "col_bad_mask": det_v22["col_bad_mask"],
        "is_blackout": det_v22["is_blackout"],
        "is_flash": det_v22["is_flash"],
        "frame_bad_mask": det_v22["frame_bad_mask"],
        "good_frames": det_v22["good_frames"],
        "sat_raw": det_v22["sat_raw"],
        "sat_narrow_mask": det_v22["sat_narrow_mask"],
        "spike_mask": det_v22["spike_mask"],
        "dark_base": det_v22["dark_base"],
        "E_main": det_v22["E_main"],
        "E_env": det_v22["E_env"],
        "r_blue": det_v22["r_blue"],
    }
    try:
        q1_mod_v21.detect_anomalies_v21 = lambda _w, _s: det_compat
        return reconstruct_v21(wl, y_corrupt)
    finally:
        q1_mod_v21.detect_anomalies_v21 = orig_det_fn


def run_blind_benchmark_v22(tag: str = "Att02_6B03206", seed: int = SEED_DEFAULT):
    """Run identical 4-anomaly semi-synthetic benchmark comparing M1..M5, same-mask M5b, and M6 (v2.2)."""
    rng = np.random.default_rng(seed)
    heats = load_all_preprocessed(verify_sha256=False)
    h = heats[tag]
    wl = h.wl_cal
    sp_raw = h.spec_raw.astype(np.float64)

    base_res = reconstruct_v21(wl, sp_raw)
    S_true = base_res["spec_recon"][450:1050].copy()
    T, W = S_true.shape

    sig_field = np.sqrt(33.0 ** 2 + 0.95 * np.maximum(S_true - 510.0, 0.0))
    Y_noisy = S_true + rng.normal(0.0, sig_field)

    Y_corrupt = Y_noisy.copy()
    gt_col_bad = np.zeros(W, dtype=bool)
    gt_blackout = np.zeros(T, dtype=bool)
    gt_flash = np.zeros(T, dtype=bool)
    gt_spike = np.zeros((T, W), dtype=bool)

    # 1) Persistent hot pixel + 2-px CTE tail at ~383.3 nm + 4-px UV edge defect at 346 nm
    j_hot = int(np.argmin(np.abs(wl - 383.3)))
    Y_corrupt[:, j_hot] += 1350.0
    Y_corrupt[:, j_hot + 1] += 240.0
    Y_corrupt[:, j_hot + 2] += 85.0
    gt_col_bad[j_hot : j_hot + 3] = True

    j_edge = int(np.argmin(np.abs(wl - 346.0)))
    Y_corrupt[:, j_edge : j_edge + 4] += 420.0
    gt_col_bad[j_edge : j_edge + 4] = True

    # 2) Severe blackouts (multi-frame + isolated)
    for a, b in [(80, 91), (240, 246), (140, 142), (310, 313), (420, 428)]:
        atten = rng.uniform(0.12, 0.38, size=(b - a, 1))
        Y_corrupt[a:b] = 510.0 + atten * (Y_corrupt[a:b] - 510.0)
        gt_blackout[a:b] = True
    for r in [50, 120, 175, 205, 285, 355, 390, 465, 510, 545]:
        Y_corrupt[r] = 510.0 + 0.25 * (Y_corrupt[r] - 510.0)
        gt_blackout[r] = True

    # 3) Whole-frame bloomed saturation flashes
    flash_rows = [160, 161, 340, 490, 491]
    for r in flash_rows:
        Y_corrupt[r] = 510.0 + 3.4 * (S_true[r] - 510.0)
        Y_corrupt[r, (wl >= 580.0) & (wl <= 850.0)] = 65535.0
        gt_flash[r] = True

    # 4) Random cosmic-ray transient spikes
    valid_r = np.where(~(gt_blackout | gt_flash))[0]
    spike_r = rng.choice(valid_r, size=1500, replace=True)
    spike_c = rng.integers(15, W - 15, size=1500)
    for r, c in zip(spike_r, spike_c):
        if gt_col_bad[c]:
            continue
        amp = rng.uniform(9.0, 22.0) * sig_field[r, c] * rng.choice([-1.0, 1.0], p=[0.15, 0.85])
        Y_corrupt[r, c] += amp
        gt_spike[r, c] = True
        if rng.random() < 0.30 and not gt_col_bad[c + 1]:
            Y_corrupt[r, c + 1] += 0.65 * amp
            gt_spike[r, c + 1] = True

    Y_corrupt = np.clip(Y_corrupt, 0.0, 65535.0)
    gt_any = gt_col_bad[None, :] | gt_blackout[:, None] | gt_flash[:, None] | gt_spike

    det_v22 = detect_anomalies_v22(wl, Y_corrupt)
    pred_any = det_v22["col_bad_mask"][None, :] | det_v22["frame_bad_mask"][:, None] | det_v22["spike_mask"]
    peak_band = ((wl >= 586.0) & (wl <= 592.0)) | ((wl >= 763.0) & (wl <= 772.5))
    clean_peak_zone = (~gt_any) & peak_band[None, :]

    det_report = {
        "All_Pixel_Mask_P/R/F1": _f1_stats(gt_any, pred_any),
        "Blackout_Frame_P/R/F1": _f1_stats(gt_blackout, det_v22["is_blackout"]),
        "Flash_Frame_P/R/F1": _f1_stats(gt_flash, det_v22["is_flash"]),
        "Persistent_BadCol_P/R/F1": _f1_stats(gt_col_bad, det_v22["col_bad_mask"]),
        "Transient_Spike_P/R/F1": _f1_stats(gt_spike, det_v22["spike_mask"]),
        "NaK_Peak_FalsePositive_%": round(float(det_v22["spike_mask"][clean_peak_zone].mean() * 100.0), 4),
    }

    methods = {}
    t0 = time.perf_counter()
    methods["M1_2D_Median_SG"] = (_unwrap_hat(method_m1_median_sg(Y_corrupt)), time.perf_counter() - t0, "-")
    t0 = time.perf_counter()
    methods["M2_v1_Hampel_Spline"] = (_unwrap_hat(method_m2_v1_hampel_spline(wl, Y_corrupt)), time.perf_counter() - t0, "14")
    t0 = time.perf_counter()
    m3_hat, k_m3 = method_m3_unwhitened_gd(wl, Y_corrupt)
    methods["M3_Unwhitened_GD_SVD"] = (m3_hat, time.perf_counter() - t0, str(k_m3))
    t0 = time.perf_counter()
    methods["M4_Cleaned_2D_BSpline"] = (_unwrap_hat(method_m4_cleaned_2d_bspline(wl, Y_corrupt)), time.perf_counter() - t0, "-")
    t0 = time.perf_counter()
    r5 = reconstruct_v21(wl, Y_corrupt)
    methods["M5_v21_WLR_WE_FBS"] = (r5["spec_recon"], time.perf_counter() - t0, str(r5["K_selected"]))
    t0 = time.perf_counter()
    r5b = _reconstruct_v21_with_fixed_det(wl, Y_corrupt, det_v22)
    methods["M5b_v21_SameMask_v22Det"] = (r5b["spec_recon"], time.perf_counter() - t0, str(r5b["K_selected"]))
    t0 = time.perf_counter()
    r6 = reconstruct_v22(wl, Y_corrupt)
    methods["M6_Proposed_v22_WLR_PCHIP_FBS"] = (r6["spec_recon"], time.perf_counter() - t0, str(r6["K_selected"]))

    idx_na = int(np.argmin(np.abs(wl - 589.294)))
    idx_k = int(np.argmin(np.abs(wl - 766.490)))
    rows = []
    for mname, (hat, elapsed, k_str) in methods.items():
        err_all = hat - S_true
        rmse_global = float(np.sqrt(np.mean(err_all ** 2)))
        rmse_masked = float(np.sqrt(np.mean(err_all[gt_any] ** 2)))
        rmse_clean = float(np.sqrt(np.mean(err_all[~gt_any] ** 2)))
        rmse_bo11 = float(np.sqrt(np.mean(err_all[80:91] ** 2)))
        rmse_flash = float(np.sqrt(np.mean(err_all[flash_rows] ** 2)))
        na_mae = float(
            np.mean(np.abs(hat[~(gt_blackout | gt_flash), idx_na] - S_true[~(gt_blackout | gt_flash), idx_na]))
            / np.mean(S_true[~(gt_blackout | gt_flash), idx_na])
            * 100.0
        )
        k_mae = float(
            np.mean(np.abs(hat[~(gt_blackout | gt_flash), idx_k] - S_true[~(gt_blackout | gt_flash), idx_k]))
            / np.mean(S_true[~(gt_blackout | gt_flash), idx_k])
            * 100.0
        )
        snr_db = float(20.0 * np.log10(np.linalg.norm(S_true) / (np.linalg.norm(err_all) + 1e-9)))
        rows.append(
            {
                "Method": mname,
                "Rank_K": k_str,
                "Global_RMSE": round(rmse_global, 2),
                "Clean_Denoise_RMSE": round(rmse_clean, 2),
                "Anomaly_Repair_RMSE": round(rmse_masked, 2),
                "11Frame_Blackout_RMSE": round(rmse_bo11, 2),
                "650Col_Flash_RMSE": round(rmse_flash, 2),
                "Na589_MAE%": round(na_mae, 3),
                "K766_MAE%": round(k_mae, 3),
                "Recon_SNR_dB": round(snr_db, 2),
                "Time_s": round(elapsed, 2),
            }
        )
    return det_report, pd.DataFrame(rows)


def run_nonlowrank_physical_benchmark_v22(tag: str = "Att03_6B03270", seed: int = SEED_DEFAULT) -> pd.DataFrame:
    """
    Full-rank physical radiative-transfer benchmark (zero SVD used in ground-truth generation, immune to Inverse Crime):
      - Time-varying nonlinear Planck blackbody continuum B(wl, T_flame(t)) * detector QE * variable Mie scattering;
      - 90 localized 2D spatiotemporal slag-fume absorption/scattering eddies inducing genuine full rank (sv > 1 rank >= 60);
      - Temperature-broadened & micro-shifted Voigt-like (Gaussian + Lorentzian) Na (589.294 nm) & K (766.490, 769.896 nm) doublets,
        plus sharp 1-frame combustion flare at frame 220 to audit off-grid half-step continuous interpolation overshoot;
      - Hardware defects: dead edge pixels [0..2], 383.29 nm persistent hot pixel, 11-frame blackout, transient spark flashes,
        narrow K-line clipping, and cosmic-ray spikes.
    """
    rng = np.random.default_rng(seed)
    heats = load_all_preprocessed(verify_sha256=False)
    wl = heats[tag].wl_cal.copy()
    T_sim, W_sim = 500, len(wl)
    t_sim = 0.5 * np.arange(T_sim, dtype=np.float64)

    T_flame = (
        1720.0
        + 430.0 * (np.sin(np.linspace(0.2, 2.9, T_sim)) ** 1.4)
        + 65.0 * np.sin(0.11 * t_sim)
        + 35.0 * np.cos(0.27 * t_sim)
    )
    # Valid 1-frame physical decarburization flare (unsaturated) to test continuous half-step shape preservation
    T_flame[220] += 135.0

    lam_m = wl * 1e-9
    planck_raw = (lam_m[None, :] ** -5) / (np.exp(1.4388e-2 / (lam_m[None, :] * T_flame[:, None])) - 1.0)
    planck_norm = planck_raw / np.percentile(planck_raw, 99.2)
    qe_wl = (1.0 / (1.0 + np.exp(-(wl - 435.0) / 18.0))) * (1.0 - 0.35 * np.maximum(wl - 920.0, 0.0) / 110.0)
    mie_scatter = (wl[None, :] / 700.0) ** (-0.40 + 0.35 * np.sin(0.05 * t_sim)[:, None])

    eddies = np.zeros((T_sim, W_sim), dtype=np.float64)
    for _ in range(90):
        tc_e = rng.uniform(10.0, 240.0)
        wc_e = rng.uniform(440.0, 960.0)
        st_e = rng.uniform(3.0, 12.0)
        sw_e = rng.uniform(8.0, 35.0)
        amp_e = rng.normal(0.0, 110.0)
        eddies += amp_e * np.exp(-0.5 * ((t_sim[:, None] - tc_e) / st_e) ** 2 - 0.5 * ((wl[None, :] - wc_e) / sw_e) ** 2)

    cont = np.maximum(31000.0 * planck_norm * qe_wl[None, :] * mie_scatter + eddies, 0.0)
    gam_na = 0.55 + 0.18 * ((T_flame - 1700.0) / 500.0) ** 2
    gam_k = 0.65 + 0.22 * ((T_flame - 1700.0) / 500.0) ** 2
    shift_t = 0.04 * np.sin(0.17 * t_sim)

    na_prof = (
        0.6 * np.exp(-0.5 * ((wl[None, :] - (589.294 + shift_t[:, None])) / gam_na[:, None]) ** 2)
        + 0.4 / (1.0 + ((wl[None, :] - 589.294) / (1.3 * gam_na[:, None])) ** 2)
    )
    k1_prof = (
        0.6 * np.exp(-0.5 * ((wl[None, :] - (766.490 + shift_t[:, None])) / gam_k[:, None]) ** 2)
        + 0.4 / (1.0 + ((wl[None, :] - 766.490) / (1.3 * gam_k[:, None])) ** 2)
    )
    k2_prof = 0.76 * (
        0.6 * np.exp(-0.5 * ((wl[None, :] - (769.896 + shift_t[:, None])) / gam_k[:, None]) ** 2)
        + 0.4 / (1.0 + ((wl[None, :] - 769.896) / (1.3 * gam_k[:, None])) ** 2)
    )
    amp_alk = np.clip((T_flame - 1650.0) / 520.0, 0.05, 1.35) ** 1.55
    S_true = 480.0 + cont + (21000.0 * amp_alk)[:, None] * na_prof + (24500.0 * amp_alk)[:, None] * (k1_prof + k2_prof)

    sv_true = np.linalg.svd(S_true - S_true.mean(axis=0, keepdims=True), compute_uv=False)
    true_rank_gt1 = int((sv_true > 1.0).sum())

    sig_field = np.sqrt(33.0 ** 2 + 0.90 * np.maximum(S_true - 480.0, 0.0))
    Y_corrupt = S_true + rng.normal(0.0, sig_field)
    gt_bad = np.zeros((T_sim, W_sim), dtype=bool)
    gt_bad_frames = np.zeros(T_sim, dtype=bool)

    # Dead UV edge duplicate cols [0..2] + 383.29 nm persistent hot pixel
    Y_corrupt[:, :3] = Y_corrupt[:, 3:4] + 380.0
    gt_bad[:, :3] = True
    j_hot = int(np.argmin(np.abs(wl - 383.29)))
    Y_corrupt[:, j_hot] += 1350.0
    gt_bad[:, j_hot] = True

    # 11-frame optical blackout + 2 broadband spark flashes (including moderate 220-col splash flash!)
    Y_corrupt[180:191] = 480.0 + 0.12 * (Y_corrupt[180:191] - 480.0)
    gt_bad[180:191, :] = True
    gt_bad_frames[180:191] = True

    Y_corrupt[260] = 480.0 + 4.2 * (S_true[260] - 480.0)
    Y_corrupt[260, (wl >= 560.0) & (wl <= 860.0)] = 65535.0
    gt_bad[260, :] = True
    gt_bad_frames[260] = True

    Y_corrupt[340] = 480.0 + 2.6 * (S_true[340] - 480.0)
    Y_corrupt[340, (wl >= 640.0) & (wl <= 735.0)] = 65535.0
    gt_bad[340, :] = True
    gt_bad_frames[340] = True

    gt_bad |= Y_corrupt >= 65535.0
    for rs, cs in [(95, 650), (140, 1100), (310, 1450), (410, 820), (455, 980)]:
        Y_corrupt[rs, cs] += 12000.0
        gt_bad[rs, cs] = True
    Y_corrupt = np.clip(Y_corrupt, 120.0, 65535.0)

    t_half = 0.5 * (t_sim[:-1] + t_sim[1:])

    def _halfstep_overshoot(hat_grid: np.ndarray, surf_half: np.ndarray) -> float:
        lo_env = np.minimum(hat_grid[:-1], hat_grid[1:])
        hi_env = np.maximum(hat_grid[:-1], hat_grid[1:])
        over = np.maximum(0.0, np.maximum(surf_half - hi_env, lo_env - surf_half))
        return float(np.max(over))

    entries = []
    t0 = time.perf_counter()
    m1 = _unwrap_hat(method_m1_median_sg(Y_corrupt))
    entries.append(("M1_2D_Median_SG", "-", m1, 0.5 * (m1[:-1] + m1[1:]), time.perf_counter() - t0))

    t0 = time.perf_counter()
    m2 = _unwrap_hat(method_m2_v1_hampel_spline(wl, Y_corrupt))
    entries.append(("M2_v1_Hampel_Spline", "14", m2, 0.5 * (m2[:-1] + m2[1:]), time.perf_counter() - t0))

    t0 = time.perf_counter()
    m3, k3 = method_m3_unwhitened_gd(wl, Y_corrupt)
    entries.append(("M3_Unwhitened_GD_SVD", str(k3), m3, 0.5 * (m3[:-1] + m3[1:]), time.perf_counter() - t0))

    t0 = time.perf_counter()
    m4 = _unwrap_hat(method_m4_cleaned_2d_bspline(wl, Y_corrupt))
    entries.append(("M4_Cleaned_2D_BSpline", "-", m4, 0.5 * (m4[:-1] + m4[1:]), time.perf_counter() - t0))

    t0 = time.perf_counter()
    r5 = reconstruct_v21(wl, Y_corrupt, dt=0.5)
    m5 = r5["spec_recon"]
    m5_half = r5["eval_surface"](t_half, wl)
    entries.append(("M5_v21_WLR_WE_FBS", str(r5["K_selected"]), m5, m5_half, time.perf_counter() - t0))

    t0 = time.perf_counter()
    r6 = reconstruct_v22(wl, Y_corrupt, t_phys=t_sim)
    m6 = r6["spec_recon"]
    m6_half = r6["eval_segment_surface"](0, t_half, wl, smooth_display=False)
    entries.append(("M6_Proposed_v22_WLR_PCHIP_FBS", str(r6["K_selected"]), m6, m6_half, time.perf_counter() - t0))

    idx_na = int(np.argmin(np.abs(wl - 589.294)))
    idx_k = int(np.argmin(np.abs(wl - 766.490)))
    good_gt = ~gt_bad_frames

    rows = []
    for mname, k_str, hat, hat_half, elapsed in entries:
        err = hat - S_true
        rg = float(np.sqrt(np.mean(err ** 2)))
        rc = float(np.sqrt(np.mean(err[~gt_bad] ** 2)))
        ra = float(np.sqrt(np.mean(err[gt_bad] ** 2)))
        ov = _halfstep_overshoot(hat, hat_half)
        na_mae = float(np.mean(np.abs(hat[good_gt, idx_na] - S_true[good_gt, idx_na])) / np.mean(S_true[good_gt, idx_na]) * 100.0)
        k_mae = float(np.mean(np.abs(hat[good_gt, idx_k] - S_true[good_gt, idx_k])) / np.mean(S_true[good_gt, idx_k]) * 100.0)
        snr_db = float(20.0 * np.log10(np.linalg.norm(S_true) / (np.linalg.norm(err) + 1e-9)))
        rows.append(
            {
                "Method": mname,
                "Rank_K": k_str,
                "True_Matrix_Rank_gt1": true_rank_gt1,
                "Global_RMSE": round(rg, 2),
                "Clean_Denoise_RMSE": round(rc, 2),
                "Anomaly_Repair_RMSE": round(ra, 2),
                "OffGrid_HalfStep_Overshoot": round(ov, 2),
                "Na589_MAE%": round(na_mae, 3),
                "K766_MAE%": round(k_mae, 3),
                "Recon_SNR_dB": round(snr_db, 2),
                "Time_s": round(elapsed, 2),
            }
        )
    return pd.DataFrame(rows)


def build_v21_vs_v22_summary(root_dir: Path, v22_out_dir: Path | None = None) -> pd.DataFrame:
    """Compare v2.1 vs v2.2 acceptance tables across all 10 heats."""
    v21_csv = root_dir / "results" / "q1_v21" / "q1_all10_acceptance_table.csv"
    if v22_out_dir is None:
        v22_out_dir = root_dir / "results" / "q1_v22"
    v22_csv = v22_out_dir / "q1_v22_all10_acceptance_table.csv"
    if not (v21_csv.is_file() and v22_csv.is_file()):
        return pd.DataFrame()
    d21 = pd.read_csv(v21_csv).set_index("Tag")
    d22 = pd.read_csv(v22_csv).set_index("Tag")
    comp_rows = []
    for tag in d22.index:
        r21, r22 = d21.loc[tag], d22.loc[tag]
        comp_rows.append(
            {
                "Tag": tag,
                "BadCols_v21": int(r21["BadCols_Cnt"]),
                "BadCols_v22": int(r22["BadCols_Cnt"]),
                "BO_v21": int(r21["Blackout_Frames"]),
                "BO_v22": int(r22["Blackout_Frames"]),
                "Flash_v21": int(r21["Flash_Frames"]),
                "Flash_v22": int(r22["Flash_Frames"]),
                "Good%_v21": float(r21["GoodFrame_Ratio%"]),
                "Good%_v22": float(r22["GoodFrame_Ratio%"]),
                "NarrowSatPts_v21": int(r21["NarrowSat_Pts"]),
                "NarrowSatPts_v22": int(r22["NarrowSat_Pts"]),
                "Min_v21": float(r21["Min_Intensity"]),
                "Min_v22": float(r22["Min_Intensity"]),
                "OffGrid_MaxOv_v22": float(r22["OffGrid_MaxOvershoot"]),
                "Time_s_v21": float(r21["Time_s"]),
                "Time_s_v22": float(r22["Time_s"]),
                "Pass_v22": bool(r22["Overall_Pass"]),
            }
        )
    return pd.DataFrame(comp_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Q1 v2.2 blind benchmarks and version comparison")
    parser.add_argument("--out-dir", type=Path, help="Directory with the current v2.2 acceptance table")
    args = parser.parse_args()
    root_dir = Path(__file__).resolve().parents[2]
    out_dir = resolve_q1_v22_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== PART A: SEMI-SYNTHETIC 4-ANOMALY BLIND BENCHMARK (incl. Same-Mask Operator Ablation) ===")
    det_rep, df_bench = run_blind_benchmark_v22()
    for k, v in det_rep.items():
        print(f"  {k:28s}: {v}")
    print("\n--- 7-Entry Quantitative Comparison ---")
    print(df_bench.to_string(index=False))
    df_bench.to_csv(out_dir / "q1_v22_blind_benchmark_comparison.csv", index=False, encoding="utf-8-sig")

    print("\n=== PART B: FULL-RANK NON-LOW-RANK PHYSICAL RADIATIVE BENCHMARK (Planck + Voigt + Eddies) ===")
    df_phys = run_nonlowrank_physical_benchmark_v22()
    print(df_phys.to_string(index=False))
    df_phys.to_csv(out_dir / "q1_v22_nonlowrank_physical_benchmark.csv", index=False, encoding="utf-8-sig")

    df_comp = build_v21_vs_v22_summary(root_dir, out_dir)
    if not df_comp.empty:
        print("\n=== PART C: v2.1 vs v2.2 REAL 10-HEAT SUMMARY ===")
        print(df_comp.to_string(index=False))
        df_comp.to_csv(out_dir / "q1_v22_vs_v21_summary.csv", index=False, encoding="utf-8-sig")
    else:
        print("Version summary skipped: run the ten-heat reconstruction into this output directory first and ensure the v2.1 baseline table is available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
