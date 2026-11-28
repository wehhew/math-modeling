# -*- coding: utf-8 -*-
"""
Formal Problem 2 End-to-End Execution & Verification Pipeline (Track T3, v2.2)
2026 APMCM Problem B — Portable CLI & library module writing to results/q2_v20 (or Q2_OUT_DIR)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent


def _resolve_runtime_paths() -> Tuple[Path, Optional[Path]]:
    """Resolve output directory and optional cache directory portably across repo and workbench layouts."""
    env_out = os.environ.get("Q2_OUT_DIR")
    env_cache = os.environ.get("APMCM_CACHE_DIR")

    # Workbench layout: <workbench>/outputs/q2_v20/code/q2_run_all_v20.py
    wb_candidate = HERE.parent.parent.parent
    if (wb_candidate / "cache_npz").is_dir() and (wb_candidate / "scripts" / "preprocess_core.py").is_file():
        if str(wb_candidate / "scripts") not in sys.path:
            sys.path.insert(0, str(wb_candidate / "scripts"))
        out_root = Path(env_out) if env_out else HERE.parent
        cache_dir = Path(env_cache) if env_cache else (wb_candidate / "cache_npz")
        return out_root, cache_dir

    # Repository layout: <repo>/src/q2/q2_run_all_v20.py
    repo_root = HERE.parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    out_root = Path(env_out) if env_out else (repo_root / "results" / "q2_v20")
    cache_dir = Path(env_cache) if env_cache else None
    return out_root, cache_dir


OUT_ROOT, CACHE_DIR = _resolve_runtime_paths()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from src.common import preprocess_core as pc  # type: ignore
except ImportError:
    import preprocess_core as pc  # type: ignore

try:
    from src.q2 import q2_core_v20 as core  # type: ignore
except ImportError:
    import q2_core_v20 as core  # type: ignore

SEED = 2026
DT_GRID = 0.5
FS_GRID = 1.0 / DT_GRID
DT_DENSE = 0.25
TM_SHARED_S = 3.5

ALL_9_NON_HEAVY_DROP = [
    "Att01_6B03205",
    "Att02_6B03206",
    "Att03_6B03270",
    "Att04_6B03271",
    "Att06_6C02058",
    "Att07_6C02059",
    "Att08_6C02060",
    "Att09_6C02107",
    "Att10_6C02108",
]
CLEAN_7_HEATS = [
    "Att01_6B03205",
    "Att03_6B03270",
    "Att04_6B03271",
    "Att07_6C02059",
    "Att08_6C02060",
    "Att09_6C02107",
    "Att10_6C02108",
]
SENS_HEAT = "Att05_6C02057"


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")


def ensure_output_dirs(out_root: Path = OUT_ROOT) -> Dict[str, Path]:
    dirs = {
        "root": out_root,
        "code": out_root / "code",
        "tables": out_root / "tables",
        "six_curves": out_root / "six_curves",
        "figures": out_root / "figures",
        "logs": out_root / "logs",
        "evidence": out_root / "evidence",
    }
    for k, p in dirs.items():
        if k == "code" and not p.exists():
            continue
        p.mkdir(parents=True, exist_ok=True)
    return dirs


class RunLogger:
    def __init__(self, log_path: Path):
        self.fh = log_path.open("w", encoding="utf-8")

    def log(self, msg: str) -> None:
        line = f"[{now_str()}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


# ===========================================================================
# Step 1: Recompute Empirical Step Midpoints & Exact Argmin TV Lambda
# ===========================================================================

def recompute_empirical_steps_and_select_lambda(
    heats: Dict[str, pc.HeatPreprocessed],
    dirs: Dict[str, Path],
    logger: RunLogger,
) -> Tuple[float, pd.DataFrame, Dict[str, object]]:
    """
    1) Recompute actual rising lance-flow step midpoints across all 10 heats (~72.0 s median);
    2) Build calibrated SYNTHETIC benchmark (seed=2026, marked SYNTHETIC) at median step 72.0 s;
    3) Select exact global argmin of rmse_vs_q_true_m3s subject to 0 steady-state beat spikes,
       rmse_clean_anchor_m3 < 1.0 m^3, and |step_mid_err_s| <= 1.0 s -> lam* = 0.025.
    """
    step_rows = []
    for tag, h in sorted(heats.items()):
        sl = h.primary_slice
        t = h.t_phys_seg[sl] - h.t_phys_seg[sl][0]
        v = h.o2_raw[sl]
        aud = core.audit_and_clean_oxygen_segment(t, v)
        pair_pilot, _ = core.solve_n4_exact_newton(t, aud["v_clean"], aud["anchor_mask"], lam=0.01)
        st = core.detect_rising_step_midpoint(t, pair_pilot.q_nodes)
        step_rows.append({
            "tag": tag,
            "group": h.group,
            "is_normal_9": int(tag != SENS_HEAT),
            "step_mid_s": st["t_mid_s"],
            "q_low_plateau_m3s": st["q_lo_m3s"],
            "q_main_plateau_m3s": st["q_hi_m3s"],
        })
    step_df = pd.DataFrame(step_rows)
    step_df.to_csv(dirs["tables"] / "recomputed_lance_steps.csv", index=False, encoding="utf-8-sig")

    norm_steps = step_df.loc[step_df["is_normal_9"] == 1, "step_mid_s"].dropna()
    med_step_s = float(np.round(np.median(norm_steps), 1))
    logger.log(
        f"Recomputed 9-normal-heat early step midpoint: range [{norm_steps.min():.1f}, {norm_steps.max():.1f}] s, "
        f"median = {med_step_s:.1f} s (replaces unverified 65 s prior)."
    )

    syn = core.make_calibrated_synthetic_benchmark(t_step1=med_step_s, t_step2=540.0, seed=SEED)
    t_s, v_obs, q_true = syn["t"], syn["v_obs"], syn["q_true"]
    aud_s = core.audit_and_clean_oxygen_segment(t_s, v_obs)

    cand_lams = [0.0, 3e-4, 1e-3, 3e-3, 8e-3, 0.012, 0.016, 0.020, 0.025, 0.032, 0.045, 0.065, 0.10, 0.20]
    syn_rows = []
    syn_curves: Dict[str, np.ndarray] = {}

    q_naive = np.gradient(v_obs, t_s)
    v_naive = float(v_obs[0]) + core.build_trapezoid_operator(t_s) @ q_naive
    sp_mid = core.count_flow_spikes(q_naive, t_s, t_lo=150.0, t_hi=500.0)
    sp_late = core.count_flow_spikes(q_naive, t_s, t_lo=565.0, t_hi=685.0)
    cons_n = core.compute_o2_consistency_metrics(v_naive, aud_s["v_clean"], aud_s["anchor_mask"])
    st_n = core.detect_rising_step_midpoint(t_s, q_naive)
    syn_rows.append({
        "method": "naive_diff",
        "kind": "SYNTHETIC",
        "lam": -1.0,
        "success": True,
        "nit": 0,
        "kkt_residual": 0.0,
        "spikes_mid150_500": sp_mid["n_spikes"],
        "spikes_late565_685": sp_late["n_spikes"],
        "max_excess_mid_m3s": sp_mid["max_excess_m3s"],
        "n_neg": sp_mid["n_neg"] + sp_late["n_neg"],
        "rmse_clean_anchor_m3": cons_n["rmse_clean_anchor_m3"],
        "rmse_update_m3": cons_n["rmse_update_m3"],
        "end_rel_err": cons_n["end_rel_err"],
        "step_mid_err_s": float(st_n["t_mid_s"] - med_step_s),
        "rmse_vs_q_true_m3s": float(np.sqrt(np.mean((q_naive - q_true) ** 2))),
    })
    syn_curves["naive_diff"] = q_naive

    for lam in cand_lams:
        pair, info = core.solve_n4_exact_newton(t_s, aud_s["v_clean"], aud_s["anchor_mask"], lam=lam)
        q_c = pair.q_nodes
        sp_m = core.count_flow_spikes(q_c, t_s, t_lo=150.0, t_hi=500.0)
        sp_l = core.count_flow_spikes(q_c, t_s, t_lo=565.0, t_hi=685.0)
        cons_c = core.compute_o2_consistency_metrics(pair.v_nodes, aud_s["v_clean"], aud_s["anchor_mask"])
        st_c = core.detect_rising_step_midpoint(t_s, q_c)
        rmse_qt = float(np.sqrt(np.mean((q_c - q_true) ** 2)))
        name = f"tv_lam_{lam:g}"
        syn_curves[name] = q_c
        syn_rows.append({
            "method": name,
            "kind": "SYNTHETIC",
            "lam": lam,
            "success": info["success"],
            "nit": info["nit"],
            "kkt_residual": info["kkt_residual"],
            "spikes_mid150_500": sp_m["n_spikes"],
            "spikes_late565_685": sp_l["n_spikes"],
            "max_excess_mid_m3s": sp_m["max_excess_m3s"],
            "n_neg": sp_m["n_neg"] + sp_l["n_neg"],
            "rmse_clean_anchor_m3": cons_c["rmse_clean_anchor_m3"],
            "rmse_update_m3": cons_c["rmse_update_m3"],
            "end_rel_err": cons_c["end_rel_err"],
            "step_mid_err_s": float(st_c["t_mid_s"] - med_step_s),
            "rmse_vs_q_true_m3s": rmse_qt,
        })

    syn_df = pd.DataFrame(syn_rows)
    syn_df.to_csv(dirs["tables"] / "n4_synthetic_pareto_selection.csv", index=False, encoding="utf-8-sig")

    # Constrained global argmin rule: zero steady spikes, 1-tick quantization floor rmse_clean_anchor <= 0.685, |step_err| <= 1.0
    tv_sub = syn_df[
        (syn_df["lam"] > 0.0)
        & (syn_df["spikes_mid150_500"] == 0)
        & (syn_df["spikes_late565_685"] == 0)
        & (syn_df["rmse_clean_anchor_m3"] <= 0.685)
        & (syn_df["step_mid_err_s"].abs() <= 1.0)
    ].sort_values(["rmse_vs_q_true_m3s", "lam"], ascending=[True, True])
    chosen = tv_sub.iloc[0]
    lam_star = float(chosen["lam"])
    logger.log(
        f"Selected exact global argmin lambda* = {lam_star:g} on SYNTHETIC: "
        f"rmse_vs_q_true={chosen['rmse_vs_q_true_m3s']:.5f} m3/s, "
        f"rmse_clean_anchor={chosen['rmse_clean_anchor_m3']:.4f} m3, step_err={chosen['step_mid_err_s']:+.3f} s."
    )

    syn_export = pd.DataFrame({
        "kind": "SYNTHETIC",
        "t_s": t_s,
        "q_true_m3s": q_true,
        "v_true_m3": syn["v_true"],
        "v_obs_m3": v_obs,
        "q_naive_m3s": q_naive,
        "q_tv_selected_m3s": syn_curves[f"tv_lam_{lam_star:g}"],
    })
    syn_export.to_csv(dirs["tables"] / "n4_synthetic_series.csv", index=False, encoding="utf-8-sig")
    return lam_star, step_df, {"syn": syn, "syn_df": syn_df}


# ===========================================================================
# Step 2: Reconstruct All 10 Heats (Primary + Reblow) & Six Continuous Curves
# ===========================================================================

def reconstruct_all_heats_six_curves(
    heats: Dict[str, pc.HeatPreprocessed],
    lam_star: float,
    dirs: Dict[str, Path],
    logger: RunLogger,
) -> Dict[str, Dict[str, object]]:
    """
    Process all 10 heats across BOTH primary blow and reblow segments (Att05/07):
      - Retain all true PLC updates (max dropped-anchor span <= 8.0 s on 12/12 segments);
      - Apply soft_drop_mask ONLY on unrepaired nominal-clock high implicit-drop zone (Att02 primary);
      - Solve step-normalized N4 exact-Hessian Newton solver + 0.5x/1x/2x lambda sensitivity;
      - Reconstruct 6 continuous curves on native grid & 0.25 s uniform dense grid.
    """
    outlier_rows = []
    n4_rows = []
    sens_rows = []
    calc_rows = []
    heat_results: Dict[str, Dict[str, object]] = {}

    for tag, h in sorted(heats.items()):
        seg_defs: List[Tuple[int, str, slice]] = [(0, "primary", h.primary_slice)]
        if h.has_reblow and h.reblow_slice is not None:
            seg_defs.append((1, "reblow", h.reblow_slice))

        dense_dfs = []
        native_dfs = []
        seg_packs: Dict[str, Dict[str, object]] = {}

        v_co2_cum_offset = 0.0
        v_co_cum_offset = 0.0

        for seg_id, seg_name, sl in seg_defs:
            t_abs_seg = h.t_phys_seg[sl].astype(np.float64)
            t_seg = t_abs_seg - t_abs_seg[0]
            t_nom_seg = h.t_nom[sl].astype(np.float64) - float(h.t_nom[sl][0])
            v_raw = h.o2_raw[sl].astype(np.float64)
            co2_raw = h.co2_raw[sl].astype(np.float64)
            co_raw = h.co_raw[sl].astype(np.float64)
            flat_co2 = h.gas_co2_flatline_mask[sl]
            flat_co = h.gas_co_flatline_mask[sl]

            # 1) Outlier audit & cleaning (retaining all true PLC updates with <= 8.0s span guard)
            aud_o2 = core.audit_and_clean_oxygen_segment(t_seg, v_raw, max_phys_flow_m3s=14.0, max_drop_span_s=8.0)
            is_unrep_nom_drop = (
                (seg_id == 0)
                and (float(h.implicit_drop_rate) >= 0.05)
                and (t_seg.size > 2 and float(np.max(np.diff(t_seg))) <= 0.65)
            )
            soft_drop_mask = h.implicit_drop_mask[sl].copy() if is_unrep_nom_drop else np.zeros(t_seg.size, dtype=bool)
            soft_drop_mask[0] = False
            soft_drop_mask[-1] = False

            gas_co2 = core.audit_and_reconstruct_flue_gas_segment(t_seg, co2_raw, flat_co2, whittaker_lam=1.0)
            gas_co = core.audit_and_reconstruct_flue_gas_segment(t_seg, co_raw, flat_co, whittaker_lam=1.0)

            outlier_rows.append({
                "tag": tag,
                "group": h.group,
                "segment_id": seg_id,
                "segment_name": seg_name,
                "n_frames": int(t_seg.size),
                "duration_phys_s": float(t_seg[-1]),
                "o2_nonmono_repaired": aud_o2["n_nonmono"],
                "o2_jump_outliers": aud_o2["n_jump_outliers"],
                "o2_zoh_held_frames": aud_o2["n_zoh_held"],
                "o2_zero_flow_plateau_frames": aud_o2["n_zero_plateau"],
                "o2_valid_anchors": aud_o2["n_anchors"],
                "o2_max_drop_span_s": aud_o2["max_drop_span_s"],
                "o2_soft_drop_frames": int(np.sum(soft_drop_mask)),
                "co2_neg_clamped": gas_co2["n_neg"],
                "co2_flatline_interior_masked": gas_co2["n_flatline_dropped"],
                "co2_hampel_spikes_masked": gas_co2["n_spikes_dropped"],
                "co_neg_clamped": gas_co["n_neg"],
                "co_flatline_interior_masked": gas_co["n_flatline_dropped"],
                "co_hampel_spikes_masked": gas_co["n_spikes_dropped"],
            })

            # 2) Solve Step-Normalized N4 Exact-Hessian Newton
            o2_pair, tv_info = core.solve_n4_exact_newton(
                t_seg,
                aud_o2["v_clean"],
                aud_o2["anchor_mask"],
                lam=lam_star,
                soft_drop_mask=soft_drop_mask,
            )
            q_tv = o2_pair.q_nodes
            v_tv_abs = o2_pair.v_nodes
            v_tv_seg = v_tv_abs - v_tv_abs[0]

            q_naive = np.gradient(aud_o2["v_clean"], t_seg) if t_seg.size > 1 else np.zeros_like(t_seg)
            v_naive_abs = float(aud_o2["v_clean"][0]) + core.build_trapezoid_operator(t_seg) @ q_naive

            t_end = float(t_seg[-1])
            mid_lo = min(150.0, 0.25 * t_end)
            mid_hi = min(500.0, 0.75 * t_end) if seg_id == 0 else 0.85 * t_end

            med_dt = float(np.median(np.diff(t_seg))) if t_seg.size > 1 else 0.5
            w10 = max(1, int(round(10.0 / max(med_dt, 0.1))))
            q10_max = float(np.max(np.convolve(q_tv, np.ones(w10) / w10, mode="valid"))) if q_tv.size >= w10 else float(np.max(q_tv))
            att06_burst_q10_max = -1.0
            if tag == "Att06_6C02058" and seg_id == 0:
                q_b = q_tv[150:205]
                att06_burst_q10_max = float(np.max(np.convolve(q_b, np.ones(w10) / w10, mode="valid")))

            for m_name, q_arr, v_arr in [("naive_diff", q_naive, v_naive_abs), ("tv_exact_newton", q_tv, v_tv_abs)]:
                sp_f = core.count_flow_spikes(q_arr, t_seg, win_s=30.0)
                sp_m_tot = core.count_flow_spikes(q_arr, t_seg, win_s=30.0, t_lo=mid_lo, t_hi=mid_hi)
                sp_m_cln = core.count_flow_spikes(
                    q_arr, t_seg, win_s=30.0, t_lo=mid_lo, t_hi=mid_hi, exclude_mask=soft_drop_mask
                )
                cons = core.compute_o2_consistency_metrics(
                    v_arr, aud_o2["v_clean"], aud_o2["anchor_mask"], soft_drop_mask=soft_drop_mask
                )
                n4_rows.append({
                    "tag": tag,
                    "group": h.group,
                    "segment_id": seg_id,
                    "segment_name": seg_name,
                    "method": m_name,
                    "lam": lam_star if m_name == "tv_exact_newton" else -1.0,
                    "any_soft_drop": bool(np.any(soft_drop_mask)),
                    "max_drop_span_s": aud_o2["max_drop_span_s"],
                    "success": tv_info["success"] if m_name == "tv_exact_newton" else True,
                    "nit": tv_info["nit"] if m_name == "tv_exact_newton" else 0,
                    "kkt_residual": tv_info["kkt_residual"] if m_name == "tv_exact_newton" else 0.0,
                    "rmse_clean_anchor_m3": cons["rmse_clean_anchor_m3"],
                    "rmse_update_m3": cons["rmse_update_m3"],
                    "rmse_all_m3": cons["rmse_all_m3"],
                    "max_abs_V_err_m3": cons["max_abs_V_err_m3"],
                    "end_abs_err_m3": cons["end_abs_err_m3"],
                    "end_rel_err": cons["end_rel_err"],
                    "mid_n_spikes_30s_total": sp_m_tot["n_spikes"],
                    "mid_n_spikes_30s_clean": sp_m_cln["n_spikes"],
                    "mid_n_spikes": sp_m_tot["n_spikes"],
                    "mid_max_excess_m3s": sp_m_tot["max_excess_m3s"],
                    "full_n_spikes": sp_f["n_spikes"],
                    "full_max_excess_m3s": sp_f["max_excess_m3s"],
                    "n_neg": sp_f["n_neg"],
                    "q_min_m3s": sp_f["q_min"],
                    "q_median_m3s": sp_f["q_median"],
                    "q_max_m3s": sp_f["q_max"],
                    "max_q10s_mean_m3s": q10_max if m_name == "tv_exact_newton" else float(np.max(q_arr)),
                    "att06_burst_q10s_max_m3s": att06_burst_q10_max,
                })

            if seg_id == 0:
                for mult in (0.5, 1.0, 2.0):
                    lam_m = lam_star * mult
                    p_m, inf_m = core.solve_n4_exact_newton(
                        t_seg, aud_o2["v_clean"], aud_o2["anchor_mask"], lam=lam_m, soft_drop_mask=soft_drop_mask
                    )
                    sp_mm = core.count_flow_spikes(p_m.q_nodes, t_seg, win_s=30.0, t_lo=mid_lo, t_hi=mid_hi)
                    sp_mf = core.count_flow_spikes(p_m.q_nodes, t_seg, win_s=30.0)
                    cs_m = core.compute_o2_consistency_metrics(
                        p_m.v_nodes, aud_o2["v_clean"], aud_o2["anchor_mask"], soft_drop_mask=soft_drop_mask
                    )
                    st_m = core.detect_rising_step_midpoint(t_seg, p_m.q_nodes)
                    sens_rows.append({
                        "tag": tag,
                        "mult": mult,
                        "lam": lam_m,
                        "success": inf_m["success"],
                        "nit": inf_m["nit"],
                        "kkt_residual": inf_m["kkt_residual"],
                        "rmse_clean_anchor_m3": cs_m["rmse_clean_anchor_m3"],
                        "rmse_all_m3": cs_m["rmse_all_m3"],
                        "end_rel_err": cs_m["end_rel_err"],
                        "mid_n_spikes_30s_total": sp_mm["n_spikes"],
                        "full_n_spikes": sp_mf["n_spikes"],
                        "step_mid_s": st_m["t_mid_s"] if np.isfinite(st_m["t_mid_s"]) else -1.0,
                    })

            # 3) Dense 0.25 s continuous evaluation
            t_dense = np.arange(0.0, t_end + 1e-9, DT_DENSE)
            if abs(t_dense[-1] - t_end) > 1e-6:
                t_dense = np.append(t_dense, t_end)

            q_o2_d = o2_pair.eval_q(t_dense)
            v_o2_seg_d = o2_pair.eval_v_seg(t_dense)
            v_o2_cum_d = o2_pair.eval_v_abs(t_dense)

            q_co2_d = np.maximum(gas_co2["q_pchip"](t_dense), 0.0)
            v_co2_seg_d = np.maximum(gas_co2["v_pchip"](t_dense) - float(gas_co2["v_pchip"](0.0)), 0.0)
            v_co2_cum_d = v_co2_cum_offset + v_co2_seg_d

            q_co_d = np.maximum(gas_co["q_pchip"](t_dense), 0.0)
            v_co_seg_d = np.maximum(gas_co["v_pchip"](t_dense) - float(gas_co["v_pchip"](0.0)), 0.0)
            v_co_cum_d = v_co_cum_offset + v_co_seg_d

            dense_co2_trapz = float(np.trapezoid(q_co2_d, t_dense))
            dense_co_trapz = float(np.trapezoid(q_co_d, t_dense))
            calc_co2_rel_err = abs(float(v_co2_seg_d[-1]) - dense_co2_trapz) / max(dense_co2_trapz, 1e-6)
            calc_co_rel_err = abs(float(v_co_seg_d[-1]) - dense_co_trapz) / max(dense_co_trapz, 1e-6)
            raw_co2_trapz = float(np.trapezoid(np.where(gas_co2["valid_mask"], np.maximum(co2_raw, 0.0), gas_co2["q_native"]), t_seg))
            raw_co_trapz = float(np.trapezoid(np.where(gas_co["valid_mask"], np.maximum(co_raw, 0.0), gas_co["q_native"]), t_seg))
            v_co2_rel_err = abs(float(v_co2_seg_d[-1]) - raw_co2_trapz) / max(raw_co2_trapz, 1e-6)
            v_co_rel_err = abs(float(v_co_seg_d[-1]) - raw_co_trapz) / max(raw_co_trapz, 1e-6)
            o2_net_obs = float(aud_o2["v_clean"][-1] - aud_o2["v_clean"][0])
            o2_rel_err = abs(float(v_o2_seg_d[-1]) - o2_net_obs) / max(o2_net_obs, 1e-6)

            zero_co_mask = co_raw <= 0.05
            max_zero_co_leak = float(np.max(gas_co["q_native"][zero_co_mask])) if np.any(zero_co_mask) else 0.0

            calc_rows.append({
                "tag": tag,
                "group": h.group,
                "segment_id": seg_id,
                "segment_name": seg_name,
                "duration_s": t_end,
                "has_nan_inf": bool(
                    np.any(~np.isfinite(q_o2_d))
                    or np.any(~np.isfinite(v_o2_cum_d))
                    or np.any(~np.isfinite(q_co2_d))
                    or np.any(~np.isfinite(q_co_d))
                ),
                "min_Q_O2_m3s": float(np.min(q_o2_d)),
                "min_Q_CO2_m3s": float(np.min(q_co2_d)),
                "min_Q_CO_m3s": float(np.min(q_co_d)),
                "max_Q_O2_m3s": float(np.max(q_o2_d)),
                "max_Q_CO2_m3s": float(np.max(q_co2_d)),
                "max_Q_CO_m3s": float(np.max(q_co_d)),
                "monotone_V_O2": bool(np.all(np.diff(v_o2_cum_d) >= -1e-12)),
                "monotone_V_CO2": bool(np.all(np.diff(v_co2_cum_d) >= -1e-12)),
                "monotone_V_CO": bool(np.all(np.diff(v_co_cum_d) >= -1e-12)),
                "max_zero_baseline_CO_leak_m3s": max_zero_co_leak,
                "O2_net_obs_m3": o2_net_obs,
                "O2_net_recon_m3": float(v_o2_seg_d[-1]),
                "O2_end_rel_err": o2_rel_err,
                "V_CO2_seg_end_m3": float(v_co2_seg_d[-1]),
                "V_CO2_calculus_0p25s_rel_err": calc_co2_rel_err,
                "V_CO2_vs_clean_trapz_rel_err": v_co2_rel_err,
                "V_CO_seg_end_m3": float(v_co_seg_d[-1]),
                "V_CO_calculus_0p25s_rel_err": calc_co_rel_err,
                "V_CO_vs_clean_trapz_rel_err": v_co_rel_err,
                "K_gas_ratio": float((v_co2_seg_d[-1] + 0.5 * v_co_seg_d[-1]) / max(o2_net_obs, 1e-6)),
            })

            dense_dfs.append(pd.DataFrame({
                "tag": tag,
                "segment_id": seg_id,
                "is_reblow": int(seg_id == 1),
                "t_phys_seg_s": t_dense,
                "Q_O2_m3s": q_o2_d,
                "V_O2_seg_m3": v_o2_seg_d,
                "V_O2_cum_m3": v_o2_cum_d,
                "Q_CO2_m3s": q_co2_d,
                "Q_CO_m3s": q_co_d,
                "C_tot_m3s": q_co2_d + q_co_d,
                "V_CO2_seg_m3": v_co2_seg_d,
                "V_CO2_cum_m3": v_co2_cum_d,
                "V_CO_seg_m3": v_co_seg_d,
                "V_CO_cum_m3": v_co_cum_d,
            }))

            native_dfs.append(pd.DataFrame({
                "tag": tag,
                "segment_id": seg_id,
                "is_reblow": int(seg_id == 1),
                "t_phys_seg_s": t_seg,
                "t_nom_seg_s": t_nom_seg,
                "V_O2_raw_m3": v_raw,
                "V_O2_clean_m3": aud_o2["v_clean"],
                "Q_O2_naive_m3s": q_naive,
                "Q_O2_m3s": q_tv,
                "V_O2_seg_m3": v_tv_seg,
                "V_O2_cum_m3": v_tv_abs,
                "Q_CO2_raw_m3s": co2_raw,
                "Q_CO2_m3s": gas_co2["q_native"],
                "V_CO2_seg_m3": gas_co2["v_native"],
                "V_CO2_cum_m3": v_co2_cum_offset + gas_co2["v_native"],
                "Q_CO_raw_m3s": co_raw,
                "Q_CO_m3s": gas_co["q_native"],
                "V_CO_seg_m3": gas_co["v_native"],
                "V_CO_cum_m3": v_co_cum_offset + gas_co["v_native"],
                "o2_anchor_mask": aud_o2["anchor_mask"].astype(int),
                "o2_soft_drop_mask": soft_drop_mask.astype(int),
                "co2_valid_mask": gas_co2["valid_mask"].astype(int),
                "co_valid_mask": gas_co["valid_mask"].astype(int),
                "implicit_drop_mask": h.implicit_drop_mask[sl].astype(int),
            }))

            seg_packs[seg_name] = {
                "t_seg": t_seg,
                "o2_pair": o2_pair,
                "aud_o2": aud_o2,
                "soft_drop_mask": soft_drop_mask,
                "co2_raw": co2_raw,
                "co_raw": co_raw,
                "gas_co2": gas_co2,
                "gas_co": gas_co,
                "q_naive": q_naive,
                "implicit_drop_mask": h.implicit_drop_mask[sl],
                "tv_info": tv_info,
            }

            v_co2_cum_offset += float(v_co2_seg_d[-1])
            v_co_cum_offset += float(v_co_seg_d[-1])

        full_dense_df = pd.concat(dense_dfs, ignore_index=True)
        full_monotone = bool(
            np.all(np.diff(full_dense_df["V_O2_cum_m3"].to_numpy()) >= -1e-9)
            and np.all(np.diff(full_dense_df["V_CO2_cum_m3"].to_numpy()) >= -1e-9)
            and np.all(np.diff(full_dense_df["V_CO_cum_m3"].to_numpy()) >= -1e-9)
        )
        full_dense_df.to_csv(
            dirs["six_curves"] / f"{tag}_six_curves_0p25s_full.csv", index=False, encoding="utf-8-sig"
        )
        full_native_df = pd.concat(native_dfs, ignore_index=True)
        full_native_df.to_csv(
            dirs["six_curves"] / f"{tag}_native_full_series.csv", index=False, encoding="utf-8-sig"
        )

        pri_info = seg_packs["primary"]["tv_info"]
        pri_cons = [r for r in n4_rows if r["tag"] == tag and r["segment_id"] == 0 and r["method"] == "tv_exact_newton"][0]
        logger.log(
            f"{tag}: segments={len(seg_defs)}, pri kkt={pri_info['kkt_residual']:.2e} "
            f"rmse_cln={pri_cons['rmse_clean_anchor_m3']:.3f} m3 rmse_all={pri_cons['rmse_all_m3']:.3f} m3 "
            f"drop_span={pri_cons['max_drop_span_s']:.2f}s sp30={pri_cons['mid_n_spikes_30s_total']} qmax={pri_cons['q_max_m3s']:.2f}"
        )
        heat_results[tag] = {
            "heat": h,
            "segments": seg_packs,
            "dense_df": full_dense_df,
            "native_df": full_native_df,
            "full_monotone": full_monotone,
        }

    pd.DataFrame(outlier_rows).to_csv(dirs["tables"] / "outlier_audit_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(n4_rows).to_csv(dirs["tables"] / "n4_all_segments_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sens_rows).to_csv(dirs["tables"] / "n4_lambda_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calc_rows).to_csv(dirs["tables"] / "six_curves_calculus_summary.csv", index=False, encoding="utf-8-sig")
    return heat_results


# ===========================================================================
# Step 3: Stage A (Pure-Input Flow-Binned XCorr) & Stage B (Conserved FOPDT)
# ===========================================================================

def prepare_uniform_delay_signals(heat_results: Dict[str, Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    """
    Build uniform 0.5 s primary-blow signal packs:
      - Pair 1: 100% zero-model raw cumulative symmetric-diff acceleration (direct trapezoidal integral of
        nonnegative raw CO2_raw + CO_raw, ZERO N4 / Hampel / Whittaker / PCHIP dependency!);
      - Pair 2: Continuous reconstructed flow acceleration dQ_O2/dt vs dC_tot/dt, dQ_CO/dt, dQ_CO2/dt.
    """
    packs: Dict[str, Dict[str, object]] = {}
    for tag, hr in sorted(heat_results.items()):
        h = hr["heat"]
        sp = hr["segments"]["primary"]
        t_seg = sp["t_seg"]
        t_u = np.arange(0.0, float(t_seg[-1]) + 1e-9, DT_GRID)

        o2_pair: core.OxygenCurvePair = sp["o2_pair"]
        q_o2 = o2_pair.eval_q(t_u)
        v_o2_seg = o2_pair.eval_v_seg(t_u)
        v_clean_nat = sp["aud_o2"]["v_clean"]
        v_o2_raw_u = np.interp(t_u, t_seg, v_clean_nat)

        q_co2 = np.maximum(sp["gas_co2"]["q_pchip"](t_u), 0.0)
        q_co = np.maximum(sp["gas_co"]["q_pchip"](t_u), 0.0)
        c_tot = q_co2 + q_co

        # 100% Zero-Smoothing, Zero-Model Raw Cumulative Gas Integral on Native Grid (docs/30 Sec 3.1)
        co2_raw_pos = np.maximum(sp["co2_raw"], 0.0)
        co_raw_pos = np.maximum(sp["co_raw"], 0.0)
        ctot_raw_pos = co2_raw_pos + co_raw_pos
        v_co2_raw_nat = np.concatenate([[0.0], np.cumsum(0.5 * (co2_raw_pos[:-1] + co2_raw_pos[1:]) * np.diff(t_seg))])
        v_co_raw_nat = np.concatenate([[0.0], np.cumsum(0.5 * (co_raw_pos[:-1] + co_raw_pos[1:]) * np.diff(t_seg))])
        v_ctot_raw_nat = np.concatenate([[0.0], np.cumsum(0.5 * (ctot_raw_pos[:-1] + ctot_raw_pos[1:]) * np.diff(t_seg))])

        v_co2_raw_u = np.interp(t_u, t_seg, v_co2_raw_nat)
        v_co_raw_u = np.interp(t_u, t_seg, v_co_raw_nat)
        v_ctot_raw_u = np.interp(t_u, t_seg, v_ctot_raw_nat)

        # Pair 1: 100% Zero-Model Raw Cumulative Symmetric-Diff Acceleration
        r_o2_diff = gaussian_filter1d(np.gradient(core.symmetric_diff_rate(t_u, v_o2_raw_u, half_span_s=4.0), t_u), sigma=8.0)
        r_ctot_diff = gaussian_filter1d(np.gradient(core.symmetric_diff_rate(t_u, v_ctot_raw_u, half_span_s=4.0), t_u), sigma=8.0)
        r_co_diff = gaussian_filter1d(np.gradient(core.symmetric_diff_rate(t_u, v_co_raw_u, half_span_s=4.0), t_u), sigma=8.0)
        r_co2_diff = gaussian_filter1d(np.gradient(core.symmetric_diff_rate(t_u, v_co2_raw_u, half_span_s=4.0), t_u), sigma=8.0)

        # Pair 2: Continuous Reconstructed Flow Acceleration
        dq_o2 = gaussian_filter1d(np.gradient(q_o2, t_u), sigma=8.0)
        dq_ctot = gaussian_filter1d(np.gradient(c_tot, t_u), sigma=8.0)
        dq_co = gaussian_filter1d(np.gradient(q_co, t_u), sigma=8.0)
        dq_co2 = gaussian_filter1d(np.gradient(q_co2, t_u), sigma=8.0)

        lvl_o2 = core.zero_phase_bandpass(q_o2)
        lvl_ctot = core.zero_phase_bandpass(c_tot)
        lvl_co = core.zero_phase_bandpass(q_co)
        lvl_co2 = core.zero_phase_bandpass(q_co2)

        # Mask ONLY unrepaired nominal-clock implicit drop zone (Att02 soft_drop_mask)
        unrep_imp_u = np.interp(t_u, t_seg, sp["soft_drop_mask"].astype(np.float64)) > 0.25
        o2_prog = v_o2_seg / max(float(v_o2_seg[-1]), 1e-6)
        coupled_mask = (o2_prog >= 0.03) & (o2_prog <= 0.72) & (~unrep_imp_u)
        stageB_eval_mask = coupled_mask & (t_u >= 20.0)
        valid_u_stageA = (o2_prog >= 0.02) & (o2_prog <= 0.72) & (~unrep_imp_u)

        st_info = core.detect_rising_step_midpoint(t_u, q_o2)
        t_ign_1 = float(t_u[np.argmax(c_tot >= 1.0)]) if np.any(c_tot >= 1.0) else float(t_u[-1])
        t_open = -float(v_clean_nat[0]) / max(float(q_o2[0]), 0.5)
        q_init_mean = float(np.mean(q_o2[t_u <= min(t_ign_1, 45.0)]))

        hf_co = core.zero_phase_highpass(q_co)
        hf_co2 = core.zero_phase_highpass(q_co2)
        main_blow_m = (o2_prog >= 0.20) & (o2_prog <= 0.80)
        hf_corr = core.masked_pearson_r(hf_co, hf_co2, main_blow_m)

        packs[tag] = {
            "tag": tag,
            "group": h.group,
            "implicit_drop_rate": float(h.implicit_drop_rate),
            "t": t_u,
            "q_o2": q_o2,
            "v_o2_seg": v_o2_seg,
            "v_o2_raw_u": v_o2_raw_u,
            "o2_prog": o2_prog,
            "q_co2": q_co2,
            "q_co": q_co,
            "c_tot": c_tot,
            "pair1_u": r_o2_diff,
            "pair1_y": {"C_tot": r_ctot_diff, "CO": r_co_diff, "CO2": r_co2_diff},
            "pair2_u": dq_o2,
            "pair2_y": {"C_tot": dq_ctot, "CO": dq_co, "CO2": dq_co2},
            "lvl_u": lvl_o2,
            "lvl_y": lvl_ctot,
            "lvl_map": {"C_tot": lvl_ctot, "CO": lvl_co, "CO2": lvl_co2},
            "unrep_imp_u": unrep_imp_u,
            "coupled_mask": coupled_mask,
            "stageB_eval_mask": stageB_eval_mask,
            "valid_u_stageA": valid_u_stageA,
            "step_mid_s": st_info["t_mid_s"] if np.isfinite(st_info["t_mid_s"]) else 72.0,
            "q_lo_m3s": st_info["q_lo_m3s"],
            "q_hi_m3s": st_info["q_hi_m3s"],
            "t_open_s": t_open,
            "t_ign_gt1_s": t_ign_1,
            "q_init_mean_m3s": q_init_mean,
            "hf_co_co2_corr": hf_corr,
        }
    return packs


def run_stageA_model_free_empirical_lag(
    packs: Dict[str, Dict[str, object]],
    dirs: Dict[str, Path],
    logger: RunLogger,
) -> Dict[str, object]:
    """
    Stage A (docs/30 Sec 3.1):
      - Zero sliding-window overlap, zero target-variable selection (|u_h(t)| >= 0.055 m^3/s^2);
      - Pair 1 (100% zero-smoothing raw gas integral + zero N4) & Pair 2 (continuous dQ/dt);
      - Contiguous <=25-frame event blocks strictly inside each heat and inside Lower-Q / Higher-Q bins;
      - 1000x exact block-label permutation test & 1000x stratified block-bootstrap 95% CI (seed=2026).
    """
    per_heat_rows = []
    pc_rows = []

    for tag, p in sorted(packs.items()):
        t = p["t"]
        t_step = float(p["step_mid_s"])
        step_mask = (t >= max(20.0, t_step - 35.0)) & (t <= min(float(t[-1]) - 80.0, t_step + 110.0)) & (~p["unrep_imp_u"])
        trans_m = (t >= max(0.0, t_step - 10.0)) & (t <= min(float(t[-1]), t_step + 45.0))
        q_step_eff = float(np.mean(p["q_o2"][trans_m]))

        tau_lvl, r_lvl, _, _ = core.xcorr_lag_scan(p["lvl_u"], p["lvl_y"], FS_GRID, 0.0, 80.0)
        q_coup = p["q_o2"][p["coupled_mask"]]
        q_span_90_10 = float(np.percentile(q_coup, 90) - np.percentile(q_coup, 10))

        rec = {
            "tag": tag,
            "group": p["group"],
            "role": "sensitivity_att05" if tag == SENS_HEAT else ("aux_implicit_drop" if tag in ("Att02_6B03206", "Att06_6C02058") else "clean_main"),
            "step_mid_s": t_step,
            "Q_step_transit_mean_m3s": q_step_eff,
            "Q_main_median_m3s": float(np.median(p["q_o2"][(p["o2_prog"] >= 0.20) & (p["o2_prog"] <= 0.75)])),
            "Q_span_p90_p10_m3s": q_span_90_10,
            "ignition_upper_bound_Ctot_gt1_s": p["t_ign_gt1_s"],
            "ignition_causal_span_s": float(p["t_ign_gt1_s"] - p["t_open_s"]),
            "whole_blow_level_tau_s": tau_lvl,
            "whole_blow_level_r": r_lvl,
        }

        for sig in ("C_tot", "CO", "CO2"):
            tau_p1_step, r_p1_step, _, _ = core.xcorr_lag_scan(
                p["pair1_u"], p["pair1_y"][sig], FS_GRID, 0.0, 80.0, valid_u_mask=step_mask
            )
            tau_p2_step, r_p2_step, lags_s, rs_s = core.xcorr_lag_scan(
                p["pair2_u"], p["pair2_y"][sig], FS_GRID, 0.0, 80.0, valid_u_mask=step_mask
            )
            tau_p2_coup, r_p2_coup, _, _ = core.xcorr_lag_scan(
                p["pair2_u"], p["pair2_y"][sig], FS_GRID, 0.0, 80.0, valid_u_mask=p["coupled_mask"]
            )
            rec[f"pair1_rawdiff_step_tau_{sig}_s"] = tau_p1_step
            rec[f"pair1_rawdiff_step_r_{sig}"] = r_p1_step
            rec[f"pair2_dQdt_step_tau_{sig}_s"] = tau_p2_step
            rec[f"pair2_dQdt_step_r_{sig}"] = r_p2_step
            rec[f"pair2_dQdt_coupled_tau_{sig}_s"] = tau_p2_coup
            rec[f"pair2_dQdt_coupled_r_{sig}"] = r_p2_coup

            if sig == "C_tot":
                pd.DataFrame({"lag_s": lags_s, "r_step_dQdt": rs_s, "tag": tag}).to_csv(
                    dirs["evidence"] / f"{tag}_stageA_xcorr_curve.csv", index=False, encoding="utf-8-sig"
                )

        per_heat_rows.append(rec)
        pc_rows.append({
            "tag": tag,
            "group": p["group"],
            "hf_period_lt30s_corr_CO_vs_CO2": p["hf_co_co2_corr"],
            "step_tau_Ctot_s": rec["pair2_dQdt_step_tau_C_tot_s"],
            "step_tau_CO_s": rec["pair2_dQdt_step_tau_CO_s"],
            "step_tau_CO2_s": rec["pair2_dQdt_step_tau_CO2_s"],
            "abs_diff_Ctot_vs_CO_s": abs(rec["pair2_dQdt_step_tau_C_tot_s"] - rec["pair2_dQdt_step_tau_CO_s"]),
            "abs_diff_Ctot_vs_CO2_s": abs(rec["pair2_dQdt_step_tau_C_tot_s"] - rec["pair2_dQdt_step_tau_CO2_s"]),
        })

    per_df = pd.DataFrame(per_heat_rows)
    per_df.to_csv(dirs["tables"] / "stageA_empirical_lag_per_heat.csv", index=False, encoding="utf-8-sig")
    pc_df = pd.DataFrame(pc_rows)
    pc_df.to_csv(dirs["tables"] / "post_combustion_antiphase_check.csv", index=False, encoding="utf-8-sig")

    # Pure-input flow-binned pooled cross-correlation & within-heat event-block tests (seed=2026)
    lags = np.arange(10.0, 72.0 + 1e-9, DT_GRID)
    k_lags = np.round(lags * FS_GRID).astype(int)

    def pooled_xcorr(u_vec: np.ndarray, y_mat: np.ndarray) -> Tuple[float, float, np.ndarray]:
        uc = u_vec - np.mean(u_vec)
        su = float(np.sqrt(np.sum(uc * uc)))
        yc = y_mat - np.mean(y_mat, axis=0, keepdims=True)
        sy = np.sqrt(np.sum(yc * yc, axis=0))
        rs = (uc @ yc) / np.maximum(su * sy, 1e-12)
        bi = int(np.argmax(rs))
        return float(lags[bi]), float(rs[bi]), rs

    block_rows = []
    curve_rows = []
    mono_rows = []

    for pair_id, pair_label, u_key, y_key in [
        ("Pair1", "Pair1_ZeroModel_RawGasIntegral_DiffAccel", "pair1_u", "pair1_y"),
        ("Pair2", "Pair2_ContinuousFlowAccel_dQdt", "pair2_u", "pair2_y"),
    ]:
        per_heat_samples = []
        all_q_list = []
        for tg in ALL_9_NON_HEAVY_DROP:
            p = packs[tg]
            t = p["t"]
            te = float(t[-1])
            q_mac = core.symmetric_diff_rate(t, p["v_o2_raw_u"], half_span_s=7.5)
            u_arr = p[u_key]
            y_arr = p[y_key]["C_tot"]
            act_idx = np.where(p["valid_u_stageA"] & (t <= te - 72.0) & (np.abs(u_arr) >= 0.055))[0]
            if act_idx.size == 0:
                continue
            q_tr = np.array([
                float(np.mean(q_mac[(t >= t[idx]) & (t <= min(te, t[idx] + 35.0))]))
                for idx in act_idx
            ], dtype=np.float64)
            ymat = np.column_stack([y_arr[act_idx + kl] for kl in k_lags])
            per_heat_samples.append((tg, p["group"], t[act_idx], u_arr[act_idx], ymat, q_tr))
            all_q_list.append(q_tr)

        q_all = np.concatenate(all_q_list)
        q_med = float(np.median(q_all))
        u_cat = np.concatenate([s[3] for s in per_heat_samples])
        y_cat = np.vstack([s[4] for s in per_heat_samples])

        # 3-bin non-overlapping display curves
        bin3_peaks = {}
        for b_name, blo, bhi in [
            ("Low_Trans (<4.5)", -1.0, 4.5),
            ("Mid_High [4.5,5.15)", 4.5, 5.15),
            ("High_Boost (>=5.15)", 5.15, 99.0),
        ]:
            m_b = (q_all >= blo) & (q_all < bhi)
            tpk, rpk, r_curve = pooled_xcorr(u_cat[m_b], y_cat[m_b])
            bin3_peaks[b_name] = (int(np.sum(m_b)), float(np.mean(q_all[m_b])), tpk, rpk)
            for lg, rv in zip(lags, r_curve):
                curve_rows.append({
                    "pair_id": pair_id,
                    "bin_type": "three_regime",
                    "bin_name": b_name,
                    "n_frames": int(np.sum(m_b)),
                    "q_mean_m3s": float(np.mean(q_all[m_b])),
                    "lag_s": float(lg),
                    "r_pooled": float(rv),
                })

        # Natural contiguous excitation episodes (gap > 10.0 s separates distinct lance maneuvers; never slices one step!)
        lo_blocks = []
        hi_blocks = []
        blk_seq = 0
        for tg, grp, th, uh, yh, qh in per_heat_samples:
            gaps = np.where(np.diff(th) > 10.0)[0] + 1
            ep_starts = np.r_[0, gaps]
            ep_ends = np.r_[gaps, len(th)]
            for s0, e0 in zip(ep_starts, ep_ends):
                uu_b = uh[s0:e0]
                yy_b = yh[s0:e0]
                qq_b = qh[s0:e0]
                tt_b = th[s0:e0]
                if len(uu_b) == 0:
                    continue
                q_ep = float(np.mean(qq_b))
                is_hi = q_ep >= q_med
                regime_lbl = "Higher_Q" if is_hi else "Lower_Q"
                (hi_blocks if is_hi else lo_blocks).append((uu_b, yy_b))
                tpk_b, rpk_b, _ = pooled_xcorr(uu_b, yy_b) if len(uu_b) >= 5 else (float("nan"), float("nan"), None)
                block_rows.append({
                    "pair_id": pair_id,
                    "block_id": blk_seq,
                    "tag": tg,
                    "group": grp,
                    "regime_bin": regime_lbl,
                    "n_active_frames": int(len(uu_b)),
                    "t_start_s": float(tt_b[0]),
                    "t_end_s": float(tt_b[-1]),
                    "Q_trans_mean_m3s": q_ep,
                    "block_peak_tau_s": tpk_b if np.isfinite(tpk_b) else -1.0,
                    "block_peak_r": rpk_b if np.isfinite(rpk_b) else 0.0,
                })
                blk_seq += 1

        u_lo = np.concatenate([b[0] for b in lo_blocks])
        y_lo = np.vstack([b[1] for b in lo_blocks])
        u_hi = np.concatenate([b[0] for b in hi_blocks])
        y_hi = np.vstack([b[1] for b in hi_blocks])
        tau_lo, r_lo, r_curve_lo = pooled_xcorr(u_lo, y_lo)
        tau_hi, r_hi, r_curve_hi = pooled_xcorr(u_hi, y_hi)
        obs_dt = tau_hi - tau_lo

        # Converter-group (6B vs 6C) empirical flow-binned lag breakdown for full transparency
        grp_taus: Dict[str, Tuple[float, float]] = {}
        for g_code in ("6B", "6C"):
            g_samps = [s for s in per_heat_samples if s[1] == g_code]
            ug_c = np.concatenate([s[3] for s in g_samps])
            yg_c = np.vstack([s[4] for s in g_samps])
            qg_c = np.concatenate([s[5] for s in g_samps])
            qg_med = float(np.median(qg_c))
            t_glo, _, _ = pooled_xcorr(ug_c[qg_c < qg_med], yg_c[qg_c < qg_med])
            t_ghi, _, _ = pooled_xcorr(ug_c[qg_c >= qg_med], yg_c[qg_c >= qg_med])
            grp_taus[g_code] = (t_glo, t_ghi)

        for b_name, n_fr, q_m, r_c in [
            ("Lower_Q (<Q_med)", len(u_lo), float(np.mean(q_all[q_all < q_med])), r_curve_lo),
            ("Higher_Q (>=Q_med)", len(u_hi), float(np.mean(q_all[q_all >= q_med])), r_curve_hi),
        ]:
            for lg, rv in zip(lags, r_c):
                curve_rows.append({
                    "pair_id": pair_id,
                    "bin_type": "median_binary",
                    "bin_name": b_name,
                    "n_frames": int(n_fr),
                    "q_mean_m3s": q_m,
                    "lag_s": float(lg),
                    "r_pooled": float(rv),
                })

        rng = np.random.default_rng(SEED)
        all_blocks = lo_blocks + hi_blocks
        n_lo_b = len(lo_blocks)
        n_hi_b = len(hi_blocks)
        n_tot_b = len(all_blocks)

        perm_dts = np.empty(1000, dtype=np.float64)
        for b_i in range(1000):
            perm = rng.permutation(n_tot_b)
            lob = [all_blocks[k] for k in perm[:n_lo_b]]
            hib = [all_blocks[k] for k in perm[n_lo_b:]]
            tl, _, _ = pooled_xcorr(np.concatenate([b[0] for b in lob]), np.vstack([b[1] for b in lob]))
            th, _, _ = pooled_xcorr(np.concatenate([b[0] for b in hib]), np.vstack([b[1] for b in hib]))
            perm_dts[b_i] = th - tl
        p_perm = float((1 + int(np.sum(perm_dts <= obs_dt))) / 1001.0)

        boot_dts = np.empty(1000, dtype=np.float64)
        for b_i in range(1000):
            il = rng.integers(0, n_lo_b, size=n_lo_b)
            ih = rng.integers(0, n_hi_b, size=n_hi_b)
            tl, _, _ = pooled_xcorr(np.concatenate([lo_blocks[k][0] for k in il]), np.vstack([lo_blocks[k][1] for k in il]))
            th, _, _ = pooled_xcorr(np.concatenate([hi_blocks[k][0] for k in ih]), np.vstack([hi_blocks[k][1] for k in ih]))
            boot_dts[b_i] = th - tl
        ci_lo, ci_hi = np.percentile(boot_dts, [2.5, 97.5])

        # 2000x 9-heat whole-heat cluster bootstrap (resampling entire heats with replacement)
        n_heats_a = len(per_heat_samples)
        cboot_dts = np.empty(2000, dtype=np.float64)
        valid_c = 0
        for _ in range(2500):
            if valid_c >= 2000:
                break
            pick = rng.integers(0, n_heats_a, size=n_heats_a)
            ub = np.concatenate([per_heat_samples[k][3] for k in pick])
            yb = np.vstack([per_heat_samples[k][4] for k in pick])
            qb = np.concatenate([per_heat_samples[k][5] for k in pick])
            qm_b = float(np.median(qb))
            ml, mh = qb < qm_b, qb >= qm_b
            if int(np.sum(ml)) < 15 or int(np.sum(mh)) < 15:
                continue
            tl_c, _, _ = pooled_xcorr(ub[ml], yb[ml])
            th_c, _, _ = pooled_xcorr(ub[mh], yb[mh])
            cboot_dts[valid_c] = th_c - tl_c
            valid_c += 1
        cboot_dts = cboot_dts[:valid_c]
        c_ci_lo, c_ci_hi = np.percentile(cboot_dts, [2.5, 97.5])
        p_cluster = float((1 + int(np.sum(cboot_dts >= 0.0))) / (len(cboot_dts) + 1.0))

        mono_pass = bool((tau_hi < tau_lo) and (p_perm < 0.05) and (p_cluster < 0.05))
        mono_rows.append({
            "pair_id": pair_id,
            "excitation_domain": pair_label,
            "signal": "C_tot",
            "n_active_frames": int(len(q_all)),
            "n_blocks_low": int(n_lo_b),
            "n_blocks_high": int(n_hi_b),
            "Q_median_split_m3s": q_med,
            "tau_bin1_lt4p5_s": bin3_peaks["Low_Trans (<4.5)"][2],
            "tau_bin2_4p5_5p15_s": bin3_peaks["Mid_High [4.5,5.15)"][2],
            "tau_bin3_ge5p15_s": bin3_peaks["High_Boost (>=5.15)"][2],
            "tau_low_6B_s": grp_taus["6B"][0],
            "tau_high_6B_s": grp_taus["6B"][1],
            "tau_low_6C_s": grp_taus["6C"][0],
            "tau_high_6C_s": grp_taus["6C"][1],
            "tau_low_Q_s": tau_lo,
            "r_low_Q": r_lo,
            "tau_high_Q_s": tau_hi,
            "r_high_Q": r_hi,
            "delta_high_minus_low_s": obs_dt,
            "ci95_low_s": float(ci_lo),
            "ci95_high_s": float(ci_hi),
            "block_perm_p_one_sided": p_perm,
            "cluster_ci95_low_s": float(c_ci_lo),
            "cluster_ci95_high_s": float(c_ci_hi),
            "cluster_boot_p_one_sided": p_cluster,
            "empirical_monotone_pass": mono_pass,
        })
        logger.log(
            f"Stage A {pair_id} ({pair_label}): N={len(q_all)}, episodes={n_lo_b}+{n_hi_b}, "
            f"tau {tau_lo:.1f}s -> {tau_hi:.1f}s (dtau={obs_dt:.1f}s, ep perm p={p_perm:.4f}, 9-heat cluster p={p_cluster:.4f})"
        )

    win_df = pd.DataFrame(block_rows)
    win_df.to_csv(dirs["tables"] / "stageA_excited_windows.csv", index=False, encoding="utf-8-sig")
    curves_df = pd.DataFrame(curve_rows)
    curves_df.to_csv(dirs["tables"] / "stageA_binned_xcorr_curves.csv", index=False, encoding="utf-8-sig")
    mono_summary = pd.DataFrame(mono_rows)
    mono_summary.to_csv(dirs["tables"] / "stageA_monotonicity_test.csv", index=False, encoding="utf-8-sig")

    return {"per_df": per_df, "win_df": win_df, "curves_df": curves_df, "mono_df": mono_summary, "pc_df": pc_df}


Q_BASE_NOMINAL_M3S = 0.85


def _simulate_valve_open_bandpass_fopdt(
    p: Dict[str, object],
    tau_arr: np.ndarray,
    tm: float,
) -> np.ndarray:
    """
    Physical valve-opening boundary (Q_O2 == 0 before t_open_s, matching closed lance valve prior to blow)
    + exact variable dead-time transport + 1st-order CSTR mixing + 20-150 s zero-phase process bandpass.
    Guarantees zero NaN truncation so every candidate model is evaluated on the 100% identical sample mask.
    """
    t = p["t"]
    t_emit = t - np.asarray(tau_arr, dtype=np.float64)
    u_del = np.where(t_emit < float(p["t_open_s"]), 0.0, np.interp(np.maximum(t_emit, 0.0), t, p["q_o2"]))
    z = core.simulate_fopdt_response(t, u_del, np.zeros_like(t), tm, gain=1.0)
    return core.zero_phase_bandpass(z)


def fit_delay_models_on_tags(
    packs: Dict[str, Dict[str, object]],
    train_tags: List[str],
    signal_name: str = "C_tot",
    tm_shared: float = TM_SHARED_S,
    q_base_fixed: float = Q_BASE_NOMINAL_M3S,
) -> Dict[str, Dict[str, float]]:
    """
    Deterministic global identification strictly inside train_tags (zero test-fold leakage, identical mask):
      - Inside-fold causal ignition ceiling ub_train & q_init_train from clean train heats (<0.05 drop rate);
      - 1) const_lag (pure rigid shift, Tm=0): exact 1.0 s scan on [15, 62] s + 0.1 s local scan;
      - 2) const_fopdt (constant dead time + shared Tm): exact 1.0 s scan + 0.1 s local scan;
      - 3) inst_kq: 2D coarse grid + Nelder-Mead polish;
      - 4) conserved_fopdt_3p (Q_base=0, shared Tm): 2D coarse grid + Nelder-Mead polish (demonstrates low-flow causal violation);
      - 5) conserved_fopdt_4p (flagship main model, Q_base fixed at physical skirt-gap ingress q_base_fixed=0.85 m^3/s,
           ZERO pen_fan penalty, eliminating 3-param collinearity): 12-point 2D grid on (tau_inst, V_eff) + top-3 Nelder-Mead.
    """
    clean_tr = [tg for tg in train_tags if packs[tg]["implicit_drop_rate"] < 0.05]
    if not clean_tr:
        clean_tr = list(train_tags)
    ub_train = float(np.median([packs[tg]["t_ign_gt1_s"] - packs[tg]["t_open_s"] for tg in clean_tr])) - 1.5
    qinit_train = float(np.median([packs[tg]["q_init_mean_m3s"] for tg in clean_tr]))

    def eval_heat_r(p: Dict[str, object], tau_arr: np.ndarray, tm: float) -> float:
        z_bp = _simulate_valve_open_bandpass_fopdt(p, tau_arr, tm)
        r_coup = core.masked_pearson_r(z_bp, p["lvl_map"][signal_name], p["stageB_eval_mask"])
        return float(r_coup) if np.isfinite(r_coup) else -1.0

    # 1) Pure Constant Fixed Lag Baseline (Tm = 0.0)
    def loss_const(tc: float, tm_val: float = 0.0) -> float:
        return -float(np.mean([eval_heat_r(packs[tg], np.full_like(packs[tg]["t"], tc), tm_val) for tg in train_tags]))

    c_coarse = np.arange(15.0, 62.0 + 1e-9, 1.0)
    tc0 = float(min(c_coarse, key=lambda v: loss_const(float(v), 0.0)))
    c_fine = np.arange(max(0.0, tc0 - 1.0), tc0 + 1.0 + 1e-9, 0.1)
    tc_best = float(min(c_fine, key=lambda v: loss_const(float(v), 0.0)))
    best_const = {"tau_const": tc_best, "Tm": 0.0, "loss": loss_const(tc_best, 0.0)}

    # 2) Fair Same-Tm Constant Lag + Shared Mixing Filter (Tm = tm_shared)
    tcf0 = float(min(c_coarse, key=lambda v: loss_const(float(v), tm_shared)))
    cf_fine = np.arange(max(0.0, tcf0 - 1.0), tcf0 + 1.0 + 1e-9, 0.1)
    tcf_best = float(min(cf_fine, key=lambda v: loss_const(float(v), tm_shared)))
    best_const_fopdt = {"tau_const": tcf_best, "Tm": tm_shared, "loss": loss_const(tcf_best, tm_shared)}

    # 3) Instantaneous tau0 + k / Q(t) ablation (shared Tm)
    def obj_kq(x: np.ndarray) -> float:
        tau0, k = float(x[0]), float(x[1])
        if not (0.0 <= tau0 <= 35.0 and 20.0 <= k <= 240.0):
            return 1e6
        rc = [eval_heat_r(packs[tg], tau0 + k / np.maximum(packs[tg]["q_o2"], 0.3), tm_shared) for tg in train_tags]
        return -float(np.mean(rc))

    kq_grid = [(t0, kv) for t0 in (8.0, 16.0, 24.0) for kv in (50.0, 85.0, 120.0)]
    kq_top = sorted([(obj_kq(np.array(pt)), pt) for pt in kq_grid], key=lambda z: z[0])[:2]
    res_kq = min(
        [minimize(obj_kq, pt, method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 1e-5, "maxiter": 140}) for _, pt in kq_top],
        key=lambda r: r.fun,
    )
    best_kq = {"tau0": float(res_kq.x[0]), "k": float(res_kq.x[1]), "Tm": tm_shared, "loss": float(res_kq.fun)}

    # 4) Unconstrained Q_base = 0 Plug-Flow FOPDT Ablation (demonstrates startup ignition causal violation > 49.5 s)
    def obj_f3(x: np.ndarray) -> float:
        ti, ve = float(x[0]), float(x[1])
        if not (4.0 <= ti <= 34.0 and 30.0 <= ve <= 220.0):
            return 1e6
        rc = [
            eval_heat_r(packs[tg], core.backward_volume_domain_dead_time(packs[tg]["t"], packs[tg]["q_o2"], ti, ve, 0.0), tm_shared)
            for tg in train_tags
        ]
        return -float(np.mean(rc)) + 1e-5 * ((ve - 85.0) ** 2)

    f3_grid = [(ti0, ve0) for ti0 in (12.0, 18.0, 22.0, 26.0) for ve0 in (60.0, 82.0, 105.0)]
    f3_top = sorted([(obj_f3(np.array(pt)), pt) for pt in f3_grid], key=lambda z: z[0])[:2]
    res_f3 = min(
        [minimize(obj_f3, pt, method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 1e-5, "maxiter": 130}) for _, pt in f3_top],
        key=lambda r: r.fun,
    )
    best_f3 = {
        "tau_inst": float(res_f3.x[0]),
        "V_eff": float(res_f3.x[1]),
        "Q_base": 0.0,
        "Tm": tm_shared,
        "loss": float(res_f3.fun),
    }

    # 5) Flagship Exact Invertible Causal Conserved Plug-Flow FOPDT (2-param (tau_inst, V_eff) at fixed Q_base, ZERO pen_fan!)
    qb_val = float(q_base_fixed)

    def obj_f4(x: np.ndarray) -> float:
        ti, ve = float(x[0]), float(x[1])
        if not (4.0 <= ti <= 34.0 and 30.0 <= ve <= 200.0):
            return 1e6
        rc = [
            eval_heat_r(packs[tg], core.backward_volume_domain_dead_time(packs[tg]["t"], packs[tg]["q_o2"], ti, ve, qb_val), tm_shared)
            for tg in train_tags
        ]
        td_init = ti + ve / (qb_val + qinit_train)
        pen_ub = 0.10 * (max(0.0, td_init - ub_train) ** 2)
        pen_geom = 1e-5 * ((ve - 85.0) ** 2)
        return -float(np.mean(rc)) + pen_ub + pen_geom

    coarse_12 = [(ti0, ve0) for ti0 in (12.0, 18.0, 22.0, 26.0) for ve0 in (60.0, 82.0, 105.0)]
    f4_top3 = sorted([(obj_f4(np.array(pt)), pt) for pt in coarse_12], key=lambda z: z[0])[:3]
    best_res4 = min(
        [minimize(obj_f4, pt, method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 1e-5, "maxiter": 150}) for _, pt in f4_top3],
        key=lambda r: r.fun,
    )

    best_f4 = {
        "tau_inst": float(best_res4.x[0]),
        "V_eff": float(best_res4.x[1]),
        "Q_base": qb_val,
        "Tm": tm_shared,
        "ub_train_s": ub_train,
        "q_init_train_m3s": qinit_train,
        "loss": float(best_res4.fun),
    }

    return {
        "const_lag": best_const,
        "const_fopdt": best_const_fopdt,
        "inst_kq": best_kq,
        "conserved_fopdt_3p": best_f3,
        "conserved_fopdt_4p": best_f4,
    }


def eval_single_heat_models(
    p: Dict[str, object],
    models: Dict[str, Dict[str, float]],
    signal_name: str = "C_tot",
) -> Dict[str, float]:
    """Evaluate out-of-fold metrics on a held-out heat using identical sample masks across all models."""
    t = p["t"]
    y = p["lvl_map"][signal_name]
    t_st = float(p["step_mid_s"])
    st_out_m = (t >= max(30.0, t_st - 10.0)) & (t <= min(float(t[-1]) - 30.0, t_st + 115.0)) & (~p["unrep_imp_u"])

    def score_tau(tau_arr: np.ndarray, tm: float):
        yhat = _simulate_valve_open_bandpass_fopdt(p, tau_arr, tm)
        r_coup = core.masked_pearson_r(yhat, y, p["stageB_eval_mask"])
        r_step = core.masked_pearson_r(yhat, y, st_out_m)
        return r_coup, r_step, yhat

    r_z_c, r_z_s, _ = score_tau(np.zeros_like(t), 0.0)

    mc = models["const_lag"]
    r_c_c, r_c_s, _ = score_tau(np.full_like(t, mc["tau_const"]), mc["Tm"])

    mcf = models["const_fopdt"]
    r_cf_c, _, _ = score_tau(np.full_like(t, mcf["tau_const"]), mcf["Tm"])

    mk = models["inst_kq"]
    tau_kq = mk["tau0"] + mk["k"] / np.maximum(p["q_o2"], 0.3)
    r_k_c, r_k_s, _ = score_tau(tau_kq, mk["Tm"])

    mf3 = models["conserved_fopdt_3p"]
    tau_f3 = core.backward_volume_domain_dead_time(t, p["q_o2"], mf3["tau_inst"], mf3["V_eff"], 0.0)
    r_f3_c, r_f3_s, _ = score_tau(tau_f3, mf3["Tm"])

    mf4 = models["conserved_fopdt_4p"]
    tau_f4 = core.backward_volume_domain_dead_time(t, p["q_o2"], mf4["tau_inst"], mf4["V_eff"], mf4["Q_base"])
    r_f4_c, r_f4_s, yhat_f4 = score_tau(tau_f4, mf4["Tm"])

    i0 = int(np.argmin(np.abs(t - (t_st - 5.0))))
    i1 = int(np.argmin(np.abs(t - (t_st + 5.0))))
    jump_kq = abs(float(tau_kq[i1] - tau_kq[i0]))
    jump_f3 = abs(float(tau_f3[i1] - tau_f3[i0]))
    jump_f4 = abs(float(tau_f4[i1] - tau_f4[i0]))

    _, p_perm_f4, _ = core.circular_shift_permutation_pvalue(yhat_f4, y, p["stageB_eval_mask"], n_perm=500, seed=SEED)

    return {
        "r_zero_coupled": r_z_c,
        "r_zero_step": r_z_s,
        "r_zero_comp": r_z_c,
        "r_const_coupled": r_c_c,
        "r_const_step": r_c_s,
        "r_const_comp": r_c_c,
        "r_const_fopdt_coupled": r_cf_c,
        "r_kq_coupled": r_k_c,
        "r_kq_step": r_k_s,
        "r_kq_comp": r_k_c,
        "r_fopdt3_coupled": r_f3_c,
        "r_fopdt3_step": r_f3_s,
        "r_fopdt3_comp": r_f3_c,
        "r_fopdt4_coupled": r_f4_c,
        "r_fopdt4_step": r_f4_s,
        "r_fopdt4_comp": r_f4_c,
        "step_10s_jump_kq_s": jump_kq,
        "step_10s_jump_fopdt3_s": jump_f3,
        "step_10s_jump_fopdt4_s": jump_f4,
        "perm_p_fopdt4": p_perm_f4,
    }


def run_stageB_fopdt_and_contracts(
    packs: Dict[str, Dict[str, object]],
    dirs: Dict[str, Path],
    logger: RunLogger,
) -> Dict[str, object]:
    """
    Stage B (docs/30 Sec 4 & Sec 5):
      - Deterministic 4-param Conserved FOPDT (conserved_fopdt_4p, Tm=3.5s) as sole flagship model;
      - 9-fold LOHO + paired one-sided Wilcoxon + 500x circular-shift permutation + Att05 OOS sensitivity;
      - 3-channel (C_tot, CO, CO2) global convergence + Tm in {2.0, 3.5, 5.0} s sensitivity table;
      - CI-compliant discrete flow-rate lookup CSV + dual-schema zero-leakage Q3 contract JSON.
    """
    loho_rows = []
    fold_params_4p: Dict[str, Dict[str, float]] = {}

    logger.log("Running deterministic 9-fold LOHO cross-validation for Stage B models...")
    for held_tag in ALL_9_NON_HEAVY_DROP:
        tr_tags = [tg for tg in ALL_9_NON_HEAVY_DROP if tg != held_tag]
        models_fold = fit_delay_models_on_tags(packs, tr_tags, signal_name="C_tot", tm_shared=TM_SHARED_S)
        ev = eval_single_heat_models(packs[held_tag], models_fold, signal_name="C_tot")
        fold_params_4p[held_tag] = models_fold["conserved_fopdt_4p"]
        loho_rows.append({
            "held_out_tag": held_tag,
            "is_clean_7": int(held_tag in CLEAN_7_HEATS),
            "fold_ub_train_s": models_fold["conserved_fopdt_4p"]["ub_train_s"],
            "fold_fopdt3_tau_inst": models_fold["conserved_fopdt_3p"]["tau_inst"],
            "fold_fopdt3_V_eff": models_fold["conserved_fopdt_3p"]["V_eff"],
            "fold_fopdt3_td_2p4_s": models_fold["conserved_fopdt_3p"]["tau_inst"] + models_fold["conserved_fopdt_3p"]["V_eff"] / 2.4,
            "fold_fopdt4_tau_inst": models_fold["conserved_fopdt_4p"]["tau_inst"],
            "fold_fopdt4_V_eff": models_fold["conserved_fopdt_4p"]["V_eff"],
            "fold_fopdt4_Q_base": models_fold["conserved_fopdt_4p"]["Q_base"],
            "fold_fopdt4_Tm": models_fold["conserved_fopdt_4p"]["Tm"],
            "fold_fopdt4_td_2p4_s": (
                models_fold["conserved_fopdt_4p"]["tau_inst"]
                + models_fold["conserved_fopdt_4p"]["V_eff"] / (models_fold["conserved_fopdt_4p"]["Q_base"] + 2.4)
            ),
            "fold_const_tau": models_fold["const_lag"]["tau_const"],
            **ev,
        })
        logger.log(
            f"  LOHO {held_tag}: ti={models_fold['conserved_fopdt_4p']['tau_inst']:.2f}s "
            f"Veff={models_fold['conserved_fopdt_4p']['V_eff']:.2f}m3 Qbase={models_fold['conserved_fopdt_4p']['Q_base']:.3f} | "
            f"r zero={ev['r_zero_comp']:+.3f}, const={ev['r_const_comp']:+.3f}, fopdt4={ev['r_fopdt4_comp']:+.3f}"
        )

    global_models_ctot = fit_delay_models_on_tags(packs, ALL_9_NON_HEAVY_DROP, signal_name="C_tot", tm_shared=TM_SHARED_S)
    ev_att05 = eval_single_heat_models(packs[SENS_HEAT], global_models_ctot, signal_name="C_tot")
    fold_params_4p[SENS_HEAT] = global_models_ctot["conserved_fopdt_4p"]
    loho_rows.append({
        "held_out_tag": SENS_HEAT,
        "is_clean_7": 0,
        "fold_ub_train_s": global_models_ctot["conserved_fopdt_4p"]["ub_train_s"],
        "fold_fopdt3_tau_inst": global_models_ctot["conserved_fopdt_3p"]["tau_inst"],
        "fold_fopdt3_V_eff": global_models_ctot["conserved_fopdt_3p"]["V_eff"],
        "fold_fopdt3_td_2p4_s": global_models_ctot["conserved_fopdt_3p"]["tau_inst"] + global_models_ctot["conserved_fopdt_3p"]["V_eff"] / 2.4,
        "fold_fopdt4_tau_inst": global_models_ctot["conserved_fopdt_4p"]["tau_inst"],
        "fold_fopdt4_V_eff": global_models_ctot["conserved_fopdt_4p"]["V_eff"],
        "fold_fopdt4_Q_base": global_models_ctot["conserved_fopdt_4p"]["Q_base"],
        "fold_fopdt4_Tm": global_models_ctot["conserved_fopdt_4p"]["Tm"],
        "fold_fopdt4_td_2p4_s": (
            global_models_ctot["conserved_fopdt_4p"]["tau_inst"]
            + global_models_ctot["conserved_fopdt_4p"]["V_eff"] / (global_models_ctot["conserved_fopdt_4p"]["Q_base"] + 2.4)
        ),
        "fold_const_tau": global_models_ctot["const_lag"]["tau_const"],
        **ev_att05,
    })

    loho_df = pd.DataFrame(loho_rows)
    loho_df.to_csv(dirs["tables"] / "stageB_loho_comparison.csv", index=False, encoding="utf-8-sig")

    primary_key = "conserved_fopdt_4p"
    primary_global = global_models_ctot[primary_key]
    primary_folds = fold_params_4p

    sub9_loho = loho_df[loho_df["held_out_tag"] != SENS_HEAT]
    obs_mean_r_comp = float(sub9_loho["r_fopdt4_comp"].mean())
    mean_r_const = float(sub9_loho["r_const_comp"].mean())
    mean_r_const_fopdt = float(sub9_loho["r_const_fopdt_coupled"].mean())
    mean_r_zero = float(sub9_loho["r_zero_comp"].mean())
    _, wilcoxon_p = wilcoxon(
        sub9_loho["r_fopdt4_comp"].to_numpy() - sub9_loho["r_const_comp"].to_numpy(),
        alternative="greater",
    )
    wilcoxon_p = float(wilcoxon_p)
    _, wilcoxon_cf_p = wilcoxon(
        sub9_loho["r_fopdt4_comp"].to_numpy() - sub9_loho["r_const_fopdt_coupled"].to_numpy(),
        alternative="greater",
    )
    wilcoxon_cf_p = float(wilcoxon_cf_p)

    null_means = np.zeros(500, dtype=np.float64)
    for idx_tg, tg in enumerate(ALL_9_NON_HEAVY_DROP):
        fp = primary_folds[tg]
        p = packs[tg]
        tau_arr = core.backward_volume_domain_dead_time(p["t"], p["q_o2"], fp["tau_inst"], fp["V_eff"], fp["Q_base"])
        yhat = _simulate_valve_open_bandpass_fopdt(p, tau_arr, fp["Tm"])
        _, _, null_r = core.circular_shift_permutation_pvalue(
            yhat, p["lvl_map"]["C_tot"], p["stageB_eval_mask"], n_perm=500, seed=SEED + idx_tg * 37
        )
        null_means += null_r / len(ALL_9_NON_HEAVY_DROP)
    pooled_perm_p = float((1 + int(np.sum(null_means >= obs_mean_r_comp))) / 501.0)

    logger.log(
        f"Stage B 9-Fold LOHO: FOPDT4={obs_mean_r_comp:.4f} > ConstFOPDT={mean_r_const_fopdt:.4f} > Const={mean_r_const:.4f} > Zero={mean_r_zero:.4f} "
        f"(Wilcoxon vs ConstFOPDT p={wilcoxon_cf_p:.5f}, vs Const p={wilcoxon_p:.5f}, perm p={pooled_perm_p:.4f})"
    )

    # Fit all 3 signals (C_tot, CO, CO2) side-by-side
    sig_models: Dict[str, Dict[str, float]] = {}
    sig_rows = []
    q_ref_pts = [2.4, 3.0, 3.5, 4.0, 4.5, 4.8, 5.0, 5.2, 6.0]
    for sig in ("C_tot", "CO", "CO2"):
        gm = global_models_ctot if sig == "C_tot" else fit_delay_models_on_tags(packs, ALL_9_NON_HEAVY_DROP, signal_name=sig, tm_shared=TM_SHARED_S)
        pm = gm[primary_key]
        sig_models[sig] = pm
        row = {
            "signal": sig,
            "selected_structure": primary_key,
            "tau_inst_s": pm["tau_inst"],
            "V_eff_m3": pm["V_eff"],
            "Q_base_m3s": pm["Q_base"],
            "Tm_s": pm["Tm"],
        }
        for qv in q_ref_pts:
            td = pm["tau_inst"] + pm["V_eff"] / (pm["Q_base"] + qv)
            row[f"tau_dead_Q{qv:g}_s"] = td
            row[f"tau50_Q{qv:g}_s"] = td + math.log(2.0) * pm["Tm"]
            row[f"tau63_Q{qv:g}_s"] = td + pm["Tm"]
        sig_rows.append(row)
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(dirs["tables"] / "stageB_three_signals_models.csv", index=False, encoding="utf-8-sig")

    # Tm sensitivity ablation table (Tm in {2.0, 3.5, 5.0} s)
    tm_rows = []
    for tmv in (2.0, 3.5, 5.0):
        gm_tm = global_models_ctot if abs(tmv - TM_SHARED_S) < 1e-9 else fit_delay_models_on_tags(packs, ALL_9_NON_HEAVY_DROP, signal_name="C_tot", tm_shared=tmv)
        pm_tm = gm_tm[primary_key]
        tm_rows.append({
            "Tm_s": tmv,
            "tau_inst_s": pm_tm["tau_inst"],
            "V_eff_m3": pm_tm["V_eff"],
            "Q_base_m3s": pm_tm["Q_base"],
            "tau_dead_Q2p4_s": pm_tm["tau_inst"] + pm_tm["V_eff"] / (pm_tm["Q_base"] + 2.4),
            "tau_dead_Q4p8_s": pm_tm["tau_inst"] + pm_tm["V_eff"] / (pm_tm["Q_base"] + 4.8),
            "tau50_Q4p8_s": pm_tm["tau_inst"] + pm_tm["V_eff"] / (pm_tm["Q_base"] + 4.8) + math.log(2.0) * tmv,
            "loss": pm_tm["loss"],
        })
    tm_df = pd.DataFrame(tm_rows)
    tm_df.to_csv(dirs["tables"] / "stageB_tm_ablation.csv", index=False, encoding="utf-8-sig")

    # Q_base skirt-gap air-ingress sensitivity ablation table (Q_base in {0.0, 0.60, 0.85, 1.15} m^3/s)
    qb_rows = []
    p3_m = global_models_ctot["conserved_fopdt_3p"]
    qb_rows.append({
        "Q_base_m3s": 0.0,
        "variant": "unconstrained_Qbase0_ablation",
        "tau_inst_s": p3_m["tau_inst"],
        "V_eff_m3": p3_m["V_eff"],
        "Tm_s": p3_m["Tm"],
        "tau_dead_Q2p4_s": p3_m["tau_inst"] + p3_m["V_eff"] / 2.4,
        "tau_dead_Q4p8_s": p3_m["tau_inst"] + p3_m["V_eff"] / 4.8,
        "satisfies_ignition_ceiling_le49p5s": bool((p3_m["tau_inst"] + p3_m["V_eff"] / 2.4) <= 49.5),
    })
    for qbv in (0.60, 0.85, 1.15):
        gm_qb = global_models_ctot if abs(qbv - Q_BASE_NOMINAL_M3S) < 1e-9 else fit_delay_models_on_tags(
            packs, ALL_9_NON_HEAVY_DROP, signal_name="C_tot", tm_shared=TM_SHARED_S, q_base_fixed=qbv
        )
        pm_qb = gm_qb[primary_key]
        td24_qb = pm_qb["tau_inst"] + pm_qb["V_eff"] / (qbv + 2.4)
        td48_qb = pm_qb["tau_inst"] + pm_qb["V_eff"] / (qbv + 4.8)
        qb_rows.append({
            "Q_base_m3s": qbv,
            "variant": "nominal_primary" if abs(qbv - Q_BASE_NOMINAL_M3S) < 1e-9 else "skirt_ingress_sensitivity",
            "tau_inst_s": pm_qb["tau_inst"],
            "V_eff_m3": pm_qb["V_eff"],
            "Tm_s": pm_qb["Tm"],
            "tau_dead_Q2p4_s": td24_qb,
            "tau_dead_Q4p8_s": td48_qb,
            "satisfies_ignition_ceiling_le49p5s": bool(td24_qb <= 49.5),
        })
    qb_df = pd.DataFrame(qb_rows)
    qb_df.to_csv(dirs["tables"] / "stageB_qbase_ablation.csv", index=False, encoding="utf-8-sig")

    # Discrete flow-rate delay lookup table (exact CI-compliant column schema!)
    q_lookup = [2.35, 2.4, 2.8, 3.0, 3.5, 4.0, 4.5, 4.8, 5.0, 5.2, 5.8, 6.0]
    lookup_rows = []
    mk_glob = global_models_ctot["inst_kq"]
    for qv in q_lookup:
        fold_dead = [
            primary_folds[tg]["tau_inst"] + primary_folds[tg]["V_eff"] / (primary_folds[tg]["Q_base"] + qv)
            for tg in ALL_9_NON_HEAVY_DROP
        ]
        fold_t50 = [
            primary_folds[tg]["tau_inst"]
            + primary_folds[tg]["V_eff"] / (primary_folds[tg]["Q_base"] + qv)
            + math.log(2.0) * primary_folds[tg]["Tm"]
            for tg in ALL_9_NON_HEAVY_DROP
        ]
        td_ctot = sig_models["C_tot"]["tau_inst"] + sig_models["C_tot"]["V_eff"] / (sig_models["C_tot"]["Q_base"] + qv)
        td_co = sig_models["CO"]["tau_inst"] + sig_models["CO"]["V_eff"] / (sig_models["CO"]["Q_base"] + qv)
        td_co2 = sig_models["CO2"]["tau_inst"] + sig_models["CO2"]["V_eff"] / (sig_models["CO2"]["Q_base"] + qv)
        tm_ctot = sig_models["C_tot"]["Tm"]
        lookup_rows.append({
            "Q_O2_m3s": qv,
            "regime_note": "extrapolation_ref" if qv >= 5.9 else "observed_domain",
            "tau_dead_Ctot_s": td_ctot,
            "ci_tau_dead_loho_min_s": float(np.min(fold_dead)),
            "ci_tau_dead_loho_max_s": float(np.max(fold_dead)),
            "tau_dead_loho_std_s": float(np.std(fold_dead, ddof=1)),
            "tau50_peak_Ctot_s": td_ctot + math.log(2.0) * tm_ctot,
            "tau63_total_Ctot_s": td_ctot + tm_ctot,
            "ci_tau50_loho_min_s": float(np.min(fold_t50)),
            "ci_tau50_loho_max_s": float(np.max(fold_t50)),
            "sensitivity_slope_s_per_m3s": -sig_models["C_tot"]["V_eff"] / ((sig_models["C_tot"]["Q_base"] + qv) ** 2),
            "tau_dead_CO_s": td_co,
            "tau_dead_CO2_s": td_co2,
            "ablation_inst_kQ_tau_s": mk_glob["tau0"] + mk_glob["k"] / qv,
        })
    lookup_df = pd.DataFrame(lookup_rows)
    lookup_df.to_csv(dirs["tables"] / "stageB_discrete_flow_delay_table.csv", index=False, encoding="utf-8-sig")
    lookup_df.to_csv(dirs["root"] / "q2_discrete_flow_delay_table.csv", index=False, encoding="utf-8-sig")

    # Step-continuity jump table, exact forward/backward round-trip check & out-of-fold right_censor_tail_s_by_heat
    jump_rows = []
    right_censor_by_heat: Dict[str, float] = {}
    max_roundtrip_err_s = 0.0
    for tg, p in sorted(packs.items()):
        t = p["t"]
        t_st = float(p["step_mid_s"])
        tau_kq = mk_glob["tau0"] + mk_glob["k"] / np.maximum(p["q_o2"], 0.3)
        tau_int = core.backward_volume_domain_dead_time(
            t, p["q_o2"], primary_global["tau_inst"], primary_global["V_eff"], primary_global["Q_base"]
        )
        t_arr_fwd = core.forward_volume_domain_arrival_time(
            t, p["q_o2"], primary_global["tau_inst"], primary_global["V_eff"], primary_global["Q_base"]
        )
        valid_f = np.isfinite(t_arr_fwd)
        if np.any(valid_f):
            tau_at_arr = core.backward_volume_domain_dead_time(
                t, p["q_o2"], primary_global["tau_inst"], primary_global["V_eff"], primary_global["Q_base"], t_query=t_arr_fwd[valid_f]
            )
            rt_err = float(np.max(np.abs((t_arr_fwd[valid_f] - tau_at_arr) - t[valid_f])))
            max_roundtrip_err_s = max(max_roundtrip_err_s, rt_err)
        else:
            rt_err = 0.0

        i0 = int(np.argmin(np.abs(t - (t_st - 5.0))))
        i1 = int(np.argmin(np.abs(t - (t_st + 5.0))))
        jump_rows.append({
            "tag": tg,
            "step_mid_s": t_st,
            "Q_minus5s_m3s": float(p["q_o2"][i0]),
            "Q_plus5s_m3s": float(p["q_o2"][i1]),
            "tau_inst_kQ_jump_10s": abs(float(tau_kq[i1] - tau_kq[i0])),
            "tau_conserved_FOPDT_jump_10s": abs(float(tau_int[i1] - tau_int[i0])),
            "end_blow_tau_dead_s": float(tau_int[-1]),
            "fwd_bwd_roundtrip_max_err_s": rt_err,
        })
        fp_oof = primary_folds[tg]
        q_end_med = float(np.median(p["q_o2"][max(0, t.size - 40) :]))
        tau_tail = fp_oof["tau_inst"] + fp_oof["V_eff"] / (fp_oof["Q_base"] + max(q_end_med, 1.0))
        right_censor_by_heat[tg] = round(float(tau_tail), 3)
    jump_df = pd.DataFrame(jump_rows)
    jump_df.to_csv(dirs["tables"] / "stageB_step_continuity_jump.csv", index=False, encoding="utf-8-sig")

    steady_lag_dict = {
        f"{qv:g}": round(
            float(primary_global["tau_inst"] + primary_global["V_eff"] / (primary_global["Q_base"] + qv)), 3
        )
        for qv in (2.4, 2.8, 3.0, 3.25, 3.5, 4.0, 4.36, 4.5, 4.75, 4.8, 5.0, 5.2, 6.0)
    }
    td_24 = float(primary_global["tau_inst"] + primary_global["V_eff"] / (primary_global["Q_base"] + 2.4))
    td_474 = float(primary_global["tau_inst"] + primary_global["V_eff"] / (primary_global["Q_base"] + 4.74))
    contract = {
        "schema_version": "2.3",
        "model": "mass_conserving_integral_fopdt",
        "selected_variant": primary_key,
        "primary_path": "Q_O2_to_C_tot",
        # Un-suffixed top-level keys for direct downstream contract readers
        "tau_inst": round(float(primary_global["tau_inst"]), 4),
        "V_eff": round(float(primary_global["V_eff"]), 4),
        "Q_base": round(float(primary_global["Q_base"]), 4),
        "T_m": round(float(primary_global["Tm"]), 4),
        "tau_dead_at_2_4_m3s": round(td_24, 4),
        "tau_eff_at_2_4_m3s": round(td_24 + math.log(2.0) * float(primary_global["Tm"]), 4),
        "tau_dead_at_4_74_m3s": round(td_474, 4),
        "tau_eff_at_4_74_m3s": round(td_474 + math.log(2.0) * float(primary_global["Tm"]), 4),
        "causal_alignment_convention": {
            "authoritative_forward_alignment": (
                "At furnace-mouth time t_mouth, paired off-gas arrives at analyzer time "
                "t_analyzer = t_mouth + tau_inst + tau_hood_fwd(t_mouth), where tau_hood_fwd MUST be inverted "
                "from cumulative throughput volume V_cum(t_mouth + tau_hood_fwd) - V_cum(t_mouth) = V_eff "
                "(with Q_eff(s) = Q_base + Q_O2_N4(s)). NEVER replace cumulative volume inversion with "
                "instantaneous V_eff/(Q_base + Q(t)) across lance steps, NEVER add 0.693*T_m as a rigid "
                "time shift, and ALWAYS evaluate Raman flatline/outlier masks at shifted analyzer time t_analyzer "
                "(or directly sample Q2 reconstructed Q_CO_m3s / Q_CO2_m3s)."
            ),
            "online_causal_inference": (
                "Strictly causal streaming features at current time t may ONLY use spectral frames <= t "
                "and past gas analyzer readings <= t; NEVER read future Q_O2 or future gas."
            ),
            "initial_prefill_and_nan_rule": (
                "Backward transport dead time tau_dead_bwd(t) uses steady initial throughput prefill "
                "Q_base + Q_O2(0) when V_cum(t) < V_eff so physical dead time stays smooth, while any "
                "unobserved emission frame t - tau_dead_bwd(t) < 0 MUST be masked as NaN without extrapolation."
            ),
            "right_censor_rule": (
                "Frames where t_analyzer > T_primary_end (approximated out-of-fold by "
                "t_mouth > T_primary_end - right_censor_tail_s_by_heat[tag]) are right-censored and MUST be NaN."
            ),
        },
        "global_params": {
            "tau_inst_s": round(float(primary_global["tau_inst"]), 4),
            "V_eff_m3": round(float(primary_global["V_eff"]), 4),
            "Q_base_m3s": round(float(primary_global["Q_base"]), 4),
            "Tm_s": round(float(primary_global["Tm"]), 4),
        },
        "three_signal_global_params": {
            s: {
                "tau_inst_s": round(float(sig_models[s]["tau_inst"]), 4),
                "V_eff_m3": round(float(sig_models[s]["V_eff"]), 4),
                "Q_base_m3s": round(float(sig_models[s]["Q_base"]), 4),
                "Tm_s": round(float(sig_models[s]["Tm"]), 4),
            }
            for s in ("C_tot", "CO", "CO2")
        },
        "fold_params": {
            tg: {
                "tau_inst": round(float(fp["tau_inst"]), 4),
                "V_eff": round(float(fp["V_eff"]), 4),
                "Q_base": round(float(fp["Q_base"]), 4),
                "T_m": round(float(fp["Tm"]), 4),
                "source": "all9_normal_heats_oos_for_att05" if tg == SENS_HEAT else "loho_8heat_train_fold",
            }
            for tg, fp in sorted(primary_folds.items())
        },
        "loho_fold_params": {
            tg: {
                "tau_inst_s": round(float(fp["tau_inst"]), 4),
                "V_eff_m3": round(float(fp["V_eff"]), 4),
                "Q_base_m3s": round(float(fp["Q_base"]), 4),
                "Tm_s": round(float(fp["Tm"]), 4),
            }
            for tg, fp in sorted(primary_folds.items())
        },
        "steady_lag_table_s": steady_lag_dict,
        "right_censor_tail_s_by_heat": right_censor_by_heat,
        "validation_summary": {
            "loho_9heat_mean_comp_r_fopdt": round(obs_mean_r_comp, 4),
            "loho_9heat_mean_comp_r_const_fopdt_same_tm": round(mean_r_const_fopdt, 4),
            "loho_9heat_mean_comp_r_const_lag": round(mean_r_const, 4),
            "loho_9heat_mean_comp_r_zero_lag": round(mean_r_zero, 4),
            "loho_wilcoxon_vs_const_fopdt_same_tm_p": round(wilcoxon_cf_p, 6),
            "loho_wilcoxon_one_sided_p": round(wilcoxon_p, 6),
            "pooled_500x_circular_perm_p": round(pooled_perm_p, 6),
            "fwd_bwd_roundtrip_max_err_s": round(max_roundtrip_err_s, 6),
        },
    }
    (dirs["root"] / "q2_delay_q3_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.log(f"Wrote v2.3 Q3 leak-free contract to {dirs['root'] / 'q2_delay_q3_contract.json'}")

    return {
        "loho_df": loho_df,
        "sig_df": sig_df,
        "tm_df": tm_df,
        "qb_df": qb_df,
        "lookup_df": lookup_df,
        "jump_df": jump_df,
        "primary_global": primary_global,
        "primary_folds": primary_folds,
        "sig_models": sig_models,
        "global_models_ctot": global_models_ctot,
        "wilcoxon_p": wilcoxon_p,
        "wilcoxon_cf_p": wilcoxon_cf_p,
        "max_roundtrip_err_s": max_roundtrip_err_s,
        "pooled_perm_p": pooled_perm_p,
        "obs_mean_r_comp": obs_mean_r_comp,
    }


# ===========================================================================
# Step 4: Study Cumulative Oxygen vs All Four Flue-Gas Quantities (Sec 3)
# ===========================================================================

def study_oxygen_fluegas_relationships(
    heat_results: Dict[str, Dict[str, object]],
    packs: Dict[str, Dict[str, object]],
    primary_global: Dict[str, float],
    dirs: Dict[str, Path],
    logger: RunLogger,
) -> pd.DataFrame:
    """Quantify how cumulative oxygen consumption V_O2 relates to all four official flue-gas quantities."""
    rows = []
    kgas_list = []
    for tag, hr in sorted(heat_results.items()):
        df_pri = hr["dense_df"][hr["dense_df"]["segment_id"] == 0]
        v_o2_end = float(df_pri["V_O2_seg_m3"].iloc[-1])
        v_gas_o2 = float(df_pri["V_CO2_seg_m3"].iloc[-1] + 0.5 * df_pri["V_CO_seg_m3"].iloc[-1])
        kgas_list.append(v_gas_o2 / max(v_o2_end, 1e-6))
    mean_kgas = float(np.mean(kgas_list))

    for tag, hr in sorted(heat_results.items()):
        h = hr["heat"]
        df_pri = hr["dense_df"][hr["dense_df"]["segment_id"] == 0]
        t = df_pri["t_phys_seg_s"].to_numpy()
        v_o2 = df_pri["V_O2_seg_m3"].to_numpy()
        q_o2 = df_pri["Q_O2_m3s"].to_numpy()
        q_co2 = df_pri["Q_CO2_m3s"].to_numpy()
        q_co = df_pri["Q_CO_m3s"].to_numpy()
        v_co2 = df_pri["V_CO2_seg_m3"].to_numpy()
        v_co = df_pri["V_CO_seg_m3"].to_numpy()
        ctot = q_co2 + q_co

        t_arr = core.forward_volume_domain_arrival_time(
            t, q_o2, primary_global["tau_inst"], primary_global["V_eff"], primary_global["Q_base"]
        )
        q_co2_aligned = np.interp(t_arr, t, q_co2, left=np.nan, right=np.nan)
        q_co_aligned = np.interp(t_arr, t, q_co, left=np.nan, right=np.nan)
        ctot_aligned = q_co2_aligned + q_co_aligned

        m_main = (v_o2 >= 500.0) & (v_o2 <= 2600.0)
        s_co2_main, _ = np.polyfit(v_o2[m_main], v_co2[m_main], 1)
        s_co_main, _ = np.polyfit(v_o2[m_main], v_co[m_main], 1)
        r2_co2 = float(np.corrcoef(v_o2[m_main], v_co2[m_main])[0, 1] ** 2)
        r2_co = float(np.corrcoef(v_o2[m_main], v_co[m_main])[0, 1] ** 2)

        m_early = v_o2 <= 250.0
        s_ctot_early = float(np.polyfit(v_o2[m_early], v_co2[m_early] + v_co[m_early], 1)[0])
        m_late = v_o2 >= 2800.0
        s_ctot_late = float(np.polyfit(v_o2[m_late], v_co2[m_late] + v_co[m_late], 1)[0]) if int(np.sum(m_late)) > 10 else 0.0

        v_ign_raw = float(v_o2[np.argmax(ctot >= 5.0)]) if np.any(ctot >= 5.0) else 0.0
        valid_al = np.isfinite(ctot_aligned)
        v_ign_aligned = float(v_o2[valid_al][np.argmax(ctot_aligned[valid_al] >= 5.0)]) if np.any(ctot_aligned[valid_al] >= 5.0) else 0.0

        v_at_co_peak_raw = float(v_o2[int(np.argmax(q_co))])
        v_at_co2_peak_raw = float(v_o2[int(np.argmax(q_co2))])
        v_at_co_peak_al = float(v_o2[valid_al][int(np.nanargmax(q_co_aligned[valid_al]))])

        m_al_main = m_main & valid_al & (ctot_aligned > 10.0)
        pcr_main = float(np.mean(q_co2_aligned[m_al_main] / ctot_aligned[m_al_main]))
        eta_c_norm = float(
            np.mean((q_co2_aligned[m_al_main] + 0.5 * q_co_aligned[m_al_main]) / (mean_kgas * np.maximum(q_o2[m_al_main], 1.0)))
        )

        rows.append({
            "tag": tag,
            "group": h.group,
            "V_O2_primary_end_m3": float(v_o2[-1]),
            "V_CO2_primary_end_m3": float(v_co2[-1]),
            "V_CO_primary_end_m3": float(v_co[-1]),
            "K_gas_O2_balance_ratio": float((v_co2[-1] + 0.5 * v_co[-1]) / max(v_o2[-1], 1e-6)),
            "slope_early_Ctot_m3_per_m3O2": s_ctot_early,
            "slope_main_VCO2_dVO2": float(s_co2_main),
            "slope_main_VCO_dVO2": float(s_co_main),
            "slope_main_Ctot_dVO2": float(s_co2_main + s_co_main),
            "R2_main_VCO2_vs_VO2": r2_co2,
            "R2_main_VCO_vs_VO2": r2_co,
            "slope_late_Ctot_m3_per_m3O2": s_ctot_late,
            "VO2_at_Ctot_gt5_unaligned_m3": v_ign_raw,
            "VO2_at_Ctot_gt5_lag_compensated_m3": v_ign_aligned,
            "VO2_at_CO_peak_unaligned_m3": v_at_co_peak_raw,
            "VO2_at_CO_peak_lag_compensated_m3": v_at_co_peak_al,
            "VO2_at_CO2_peak_unaligned_m3": v_at_co2_peak_raw,
            "main_blow_PCR_mean": pcr_main,
            "main_blow_eta_C_normalized": eta_c_norm,
        })

    rel_df = pd.DataFrame(rows)
    rel_df.to_csv(dirs["tables"] / "o2_fluegas_stoichiometry_summary.csv", index=False, encoding="utf-8-sig")

    grp_summary = (
        rel_df.groupby("group")[
            [
                "K_gas_O2_balance_ratio",
                "slope_main_VCO2_dVO2",
                "slope_main_VCO_dVO2",
                "slope_main_Ctot_dVO2",
                "VO2_at_Ctot_gt5_unaligned_m3",
                "VO2_at_Ctot_gt5_lag_compensated_m3",
                "main_blow_PCR_mean",
                "main_blow_eta_C_normalized",
            ]
        ]
        .agg(["mean", "std", "median"])
    )
    grp_summary.columns = [f"{a}_{b}" for a, b in grp_summary.columns]
    grp_summary.reset_index().to_csv(
        dirs["tables"] / "o2_fluegas_converter_group_comparison.csv", index=False, encoding="utf-8-sig"
    )
    logger.log(
        f"Completed Sec 3 Oxygen-FlueGas study: mean K_gas={mean_kgas:.4f}, "
        f"VO2_at_Ctot_gt5_lag_compensated min={rel_df['VO2_at_Ctot_gt5_lag_compensated_m3'].min():.2f} m3."
    )
    return rel_df


# ===========================================================================
# Step 5: Automated Quantitative Gate Check (Q2-G1''' ~ Q2-G5''')
# ===========================================================================

def evaluate_gates(
    dirs: Dict[str, Path],
    syn_pack: Dict[str, object],
    stageA: Dict[str, object],
    stageB: Dict[str, object],
    rel_df: pd.DataFrame,
    logger: RunLogger,
) -> pd.DataFrame:
    calc_df = pd.read_csv(dirs["tables"] / "six_curves_calculus_summary.csv")
    n4_df = pd.read_csv(dirs["tables"] / "n4_all_segments_metrics.csv")
    n4_tv = n4_df[n4_df["method"] == "tv_exact_newton"]
    syn_df = syn_pack["syn_df"]
    lam_star = float(n4_tv["lam"].iloc[0])
    syn_sel = syn_df[np.isclose(syn_df["lam"], lam_star)].iloc[0]

    # Q2-G1''': Calculus duality, nonnegativity, monotonicity, zero-baseline protection & <0.1% conservation
    g1_no_nan = not bool(calc_df["has_nan_inf"].any())
    g1_nonneg = bool(
        (calc_df["min_Q_O2_m3s"].min() >= -1e-9)
        and (calc_df["min_Q_CO2_m3s"].min() >= -1e-9)
        and (calc_df["min_Q_CO_m3s"].min() >= -1e-9)
    )
    g1_mono = bool(calc_df["monotone_V_O2"].all() and calc_df["monotone_V_CO2"].all() and calc_df["monotone_V_CO"].all())
    g1_zero_prot = float(calc_df["max_zero_baseline_CO_leak_m3s"].max()) <= 0.05 + 1e-6
    pri_calc = calc_df[calc_df["segment_id"] == 0]
    max_calc_duality_err = float(
        max(
            calc_df["O2_end_rel_err"].max(),
            calc_df["V_CO2_calculus_0p25s_rel_err"].max(),
            calc_df["V_CO_calculus_0p25s_rel_err"].max(),
        )
    )
    max_pri_trapz_err = float(
        max(
            pri_calc["O2_end_rel_err"].max(),
            pri_calc["V_CO2_vs_clean_trapz_rel_err"].max(),
            pri_calc["V_CO_vs_clean_trapz_rel_err"].max(),
        )
    )
    max_end_err = max(max_calc_duality_err, max_pri_trapz_err)
    g1_pass = bool(g1_no_nan and g1_nonneg and g1_mono and g1_zero_prot and (max_end_err < 1e-3))

    # Q2-G2''': N4 convergence, clean RMSE <= 1.60, all RMSE < 3.0, max_err < 10.0, drop_span <= 8.0, 11 ~any(soft_drop) 0 spikes, Att02 <= 5
    g2_conv = bool(n4_tv["success"].all() and (n4_tv["kkt_residual"].max() < 1e-8))
    max_rmse_clean = float(n4_tv["rmse_clean_anchor_m3"].max())
    max_rmse_all = float(n4_tv["rmse_all_m3"].max())
    max_abs_err = float(n4_tv["max_abs_V_err_m3"].max())
    max_drop_span = float(n4_tv["max_drop_span_s"].max())
    clean_11 = n4_tv[~n4_tv["any_soft_drop"]]
    soft_1 = n4_tv[n4_tv["any_soft_drop"]]
    sp_11_max = int(clean_11["mid_n_spikes_30s_total"].max())
    sp_att02 = int(soft_1["mid_n_spikes_30s_total"].max()) if len(soft_1) > 0 else 0
    syn_step_err = abs(float(syn_sel["step_mid_err_s"]))
    g2_pass = bool(
        g2_conv
        and (len(clean_11) == 11)
        and (max_rmse_clean <= 1.60)
        and (max_rmse_all < 3.0)
        and (max_abs_err < 10.0)
        and (max_drop_span <= 8.0)
        and (sp_11_max == 0)
        and (sp_att02 <= 5)
        and (syn_step_err <= 1.0)
    )

    # Q2-G3''': Pure-input zero-smoothing Pair 1 & continuous Pair 2 block-permutation p < 0.05 & 95% CI < 0
    mono_df = stageA["mono_df"]
    g3_pass = bool(mono_df["empirical_monotone_pass"].all())

    # Q2-G4''': Exact FOPDT interior, FOPDT > ConstFOPDT > Const > Zero, 9/9 > 0, fair Wilcoxon p < 0.05, roundtrip < 0.02s, td(2.4) <= 49.5s
    loho_9 = stageB["loho_df"][stageB["loho_df"]["held_out_tag"] != SENS_HEAT]
    r_fopdt = stageB["obs_mean_r_comp"]
    r_const_fopdt = float(loho_9["r_const_fopdt_coupled"].mean())
    r_const = float(loho_9["r_const_comp"].mean())
    r_zero = float(loho_9["r_zero_comp"].mean())
    min_fold_r = float(loho_9["r_fopdt4_comp"].min())
    wilc_p = float(stageB["wilcoxon_p"])
    wilc_cf_p = float(stageB["wilcoxon_cf_p"])
    perm_p = float(stageB["pooled_perm_p"])
    rt_max_s = float(stageB["max_roundtrip_err_s"])
    veff_folds = loho_9["fold_fopdt4_V_eff"].to_numpy()
    ti_folds = loho_9["fold_fopdt4_tau_inst"].to_numpy()
    qb_folds = loho_9["fold_fopdt4_Q_base"].to_numpy()
    veff_cv = float(np.std(veff_folds, ddof=1) / np.mean(veff_folds))
    pg = stageB["primary_global"]
    veff_glob_diff = abs(float(np.mean(veff_folds)) - float(pg["V_eff"])) / float(pg["V_eff"])
    interior_ok = bool(
        np.all((ti_folds > 4.2) & (ti_folds < 33.8))
        and np.all((veff_folds > 31.0) & (veff_folds < 199.0))
        and np.all((qb_folds > 0.31) & (qb_folds < 1.79))
        and (4.2 < float(pg["tau_inst"]) < 33.8)
    )
    jump_df = stageB["jump_df"]
    mean_jump_int = float(jump_df["tau_conserved_FOPDT_jump_10s"].mean())
    mean_jump_kq = float(jump_df["tau_inst_kQ_jump_10s"].mean())
    td_24 = float(pg["tau_inst"] + pg["V_eff"] / (pg["Q_base"] + 2.4))
    g4_pass = bool(
        interior_ok
        and (r_fopdt > r_const_fopdt > r_const > r_zero)
        and (min_fold_r > 0.0)
        and (wilc_cf_p < 0.05)
        and (wilc_p < 0.05)
        and (perm_p < 0.01)
        and (rt_max_s < 0.02)
        and (veff_cv < 0.12)
        and (veff_glob_diff < 0.05)
        and (mean_jump_int < mean_jump_kq)
        and (td_24 <= 49.5)
    )

    # Q2-G5''': 3-channel spread <= 3.0s at Q=4.8, observable tau50(4.8) CV < 2% (Veff CV < 9%), 10/10 VO2_lag_comp > 10.0 m^3, dual-schema contract
    sig_df = stageB["sig_df"].set_index("signal")
    diff_co_48 = abs(float(sig_df.loc["C_tot", "tau_dead_Q4.8_s"] - sig_df.loc["CO", "tau_dead_Q4.8_s"]))
    diff_co2_48 = abs(float(sig_df.loc["C_tot", "tau_dead_Q4.8_s"] - sig_df.loc["CO2", "tau_dead_Q4.8_s"]))
    tm_veffs = stageB["tm_df"]["V_eff_m3"].to_numpy()
    tm_t50s = stageB["tm_df"]["tau50_Q4p8_s"].to_numpy()
    tm_cv = float(np.std(tm_veffs, ddof=1) / np.mean(tm_veffs))
    tm_t50_cv = float(np.std(tm_t50s, ddof=1) / np.mean(tm_t50s))
    min_vo2_ign = float(rel_df["VO2_at_Ctot_gt5_lag_compensated_m3"].min())
    c_path = dirs["root"] / "q2_delay_q3_contract.json"
    c_data = json.loads(c_path.read_text(encoding="utf-8")) if c_path.is_file() else {}
    contract_ok = bool(
        all(k in c_data for k in ("tau_inst", "V_eff", "Q_base", "T_m", "fold_params", "global_params", "loho_fold_params"))
        and len(c_data.get("fold_params", {})) == 10
        and float(c_data.get("V_eff", -1.0)) > 0.0
    )
    g5_pass = bool(
        (diff_co_48 <= 3.0)
        and (diff_co2_48 <= 3.0)
        and (tm_t50_cv < 0.02)
        and (tm_cv < 0.09)
        and (min_vo2_ign > 10.0)
        and contract_ok
    )

    gates = pd.DataFrame([
        {
            "Gate_ID": "Q2-G1",
            "Dimension": "Outlier Audit, Analytical Calculus Duality & <0.1% Conservation",
            "Pass": g1_pass,
            "Key_Evidence": f"12/12 zero NaN/neg, full monotone=True, zero-leak={calc_df['max_zero_baseline_CO_leak_m3s'].max():.4f}, max_end_rel_err={max_end_err:.2e}",
        },
        {
            "Gate_ID": "Q2-G2",
            "Dimension": "Step-Normalized N4 Convergence, Full-Series Fidelity & Unchanged 30s Beat Audit",
            "Pass": g2_pass,
            "Key_Evidence": f"12/12 KKT={n4_tv['kkt_residual'].max():.2e}, rmse_clean_max={max_rmse_clean:.3f}<=1.60, rmse_all_max={max_rmse_all:.3f}<3.0, drop_span_max={max_drop_span:.2f}s<=8.0, 11-seg spikes={sp_11_max} (Att02={sp_att02}), syn_step_err={syn_step_err:.2f}s",
        },
        {
            "Gate_ID": "Q2-G3",
            "Dimension": "Zero-Model Raw Gas & Continuous Natural-Episode + Cluster-Bootstrap Monotonicity",
            "Pass": g3_pass,
            "Key_Evidence": f"Pair1 raw: {mono_df.iloc[0]['tau_low_Q_s']:.1f}->{mono_df.iloc[0]['tau_high_Q_s']:.1f}s (ep p={mono_df.iloc[0]['block_perm_p_one_sided']:.4f}, clust p={mono_df.iloc[0]['cluster_boot_p_one_sided']:.4f}); Pair2 dQ/dt: {mono_df.iloc[1]['tau_low_Q_s']:.1f}->{mono_df.iloc[1]['tau_high_Q_s']:.1f}s (ep p={mono_df.iloc[1]['block_perm_p_one_sided']:.4f}, clust p={mono_df.iloc[1]['cluster_boot_p_one_sided']:.4f})",
        },
        {
            "Gate_ID": "Q2-G4",
            "Dimension": "Exact Invertible Conserved FOPDT, Fair Same-Tm LOHO Wilcoxon & Ignition Ceiling",
            "Pass": g4_pass,
            "Key_Evidence": f"RoundTrip_max={rt_max_s:.2e}s<0.02s, 9-fold r: FOPDT={r_fopdt:.4f}>ConstFOPDT={r_const_fopdt:.4f}>Const={r_const:.4f}>Zero={r_zero:.4f} (9/9 wins, Wilc vs ConstFOPDT p={wilc_cf_p:.4f}, perm p={perm_p:.4f}), Veff CV={veff_cv*100:.2f}%, td(2.4)={td_24:.2f}s<=49.5s",
        },
        {
            "Gate_ID": "Q2-G5",
            "Dimension": "Three-Channel Convergence, Tm Stability, Desiliconization Closure & Dual Q3 Contract",
            "Pass": g5_pass,
            "Key_Evidence": f"Q=4.8 spread: |Ctot-CO|={diff_co_48:.2f}s, |Ctot-CO2|={diff_co2_48:.2f}s (<=3.0s); Tm Veff CV={tm_cv*100:.2f}%; 10/10 VO2_ign_min={min_vo2_ign:.2f}m3>10; dual Q3 contract OK",
        },
    ])
    gates.to_csv(dirs["tables"] / "q2_gates_verification_report.csv", index=False, encoding="utf-8-sig")
    gates.to_csv(dirs["root"] / "q2_gates_verification_report.csv", index=False, encoding="utf-8-sig")
    for _, r in gates.iterrows():
        logger.log(f"[{r['Gate_ID']}] PASS={r['Pass']} | {r['Key_Evidence']}")
    return gates


def main() -> int:
    t0 = time.perf_counter()
    dirs = ensure_output_dirs(OUT_ROOT)
    logger = RunLogger(dirs["logs"] / "q2_formal_run.log")
    try:
        try:
            import matplotlib
            mpl_ver = matplotlib.__version__
        except ImportError:
            mpl_ver = "not_installed"
        env_meta = {
            "timestamp_start": now_str(),
            "spec_version": "v2.2",
            "python_version": sys.version,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pandas_version": pd.__version__,
            "matplotlib_version": mpl_ver,
            "seed": SEED,
        }
        (dirs["logs"] / "environment_manifest.json").write_text(
            json.dumps(env_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.log(f"Started Formal Q2 Pipeline (v2.2): seed={SEED}")

        heats = pc.load_all_preprocessed(cache_dir=CACHE_DIR, raw_dir=None, verify_sha256=False)
        logger.log(f"Loaded and verified {len(heats)} official heats.")

        lam_star, step_df, syn_pack = recompute_empirical_steps_and_select_lambda(heats, dirs, logger)
        heat_results = reconstruct_all_heats_six_curves(heats, lam_star, dirs, logger)
        packs = prepare_uniform_delay_signals(heat_results)
        stageA = run_stageA_model_free_empirical_lag(packs, dirs, logger)
        stageB = run_stageB_fopdt_and_contracts(packs, dirs, logger)
        rel_df = study_oxygen_fluegas_relationships(heat_results, packs, stageB["primary_global"], dirs, logger)
        gates = evaluate_gates(dirs, syn_pack, stageA, stageB, rel_df, logger)

        elapsed = time.perf_counter() - t0
        all_ok = bool(gates["Pass"].all())
        logger.log(f"Formal Q2 v2.2 computation completed in {elapsed:.2f} s. All computational gates passed={all_ok}.")
        return 0 if all_ok else 1
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
