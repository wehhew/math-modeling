"""
End-to-End Synthetic Blind Benchmark & v2.1 vs v2.2 Summary for Question 1 (v2.2)

Compares M1..M5 (from v2.1 benchmark) against M6 (Proposed v2.2 WLR-PCHIP-FBS) on the exact
seed=2026 semi-synthetic anomaly benchmark, and generates a side-by-side v2.1 -> v2.2 table
across all 10 real converter heats for B3 review.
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


def run_blind_benchmark_v22(tag: str = "Att02_6B03206", seed: int = SEED_DEFAULT):
    """Run identical 4-anomaly synthetic benchmark comparing M1..M5 vs M6 (v2.2)."""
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
    methods["M1_2D_Median_SG"] = (method_m1_median_sg(Y_corrupt), time.perf_counter() - t0, "-")
    t0 = time.perf_counter()
    methods["M2_v1_Hampel_Spline"] = (method_m2_v1_hampel_spline(wl, Y_corrupt), time.perf_counter() - t0, "14")
    t0 = time.perf_counter()
    m3_hat, k_m3 = method_m3_unwhitened_gd(wl, Y_corrupt)
    methods["M3_Unwhitened_GD_SVD"] = (m3_hat, time.perf_counter() - t0, str(k_m3))
    t0 = time.perf_counter()
    methods["M4_Cleaned_2D_BSpline"] = (method_m4_cleaned_2d_bspline(wl, Y_corrupt), time.perf_counter() - t0, "-")
    t0 = time.perf_counter()
    r5 = reconstruct_v21(wl, Y_corrupt)
    methods["M5_v21_WLR_WE_FBS"] = (r5["spec_recon"], time.perf_counter() - t0, str(r5["K_selected"]))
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
    parser = argparse.ArgumentParser(description="Q1 v2.2 blind benchmark and version comparison")
    parser.add_argument("--out-dir", type=Path, help="Directory with the current v2.2 acceptance table")
    args = parser.parse_args()
    root_dir = Path(__file__).resolve().parents[2]
    out_dir = resolve_q1_v22_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== PART A: END-TO-END BLIND BENCHMARK (v2.2 vs v2.1 & Baselines) ===")
    det_rep, df_bench = run_blind_benchmark_v22()
    for k, v in det_rep.items():
        print(f"  {k:28s}: {v}")
    print("\n--- 6-Method Quantitative Comparison ---")
    print(df_bench.to_string(index=False))
    df_bench.to_csv(out_dir / "q1_v22_blind_benchmark_comparison.csv", index=False, encoding="utf-8-sig")

    df_comp = build_v21_vs_v22_summary(root_dir, out_dir)
    if not df_comp.empty:
        print("\n=== PART B: v2.1 vs v2.2 REAL 10-HEAT SUMMARY ===")
        print(df_comp.to_string(index=False))
        df_comp.to_csv(out_dir / "q1_v22_vs_v21_summary.csv", index=False, encoding="utf-8-sig")
    else:
        print("Version summary skipped: run the ten-heat reconstruction into this output directory first and ensure the v2.1 baseline table is available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
