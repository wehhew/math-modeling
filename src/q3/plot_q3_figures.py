"""
Publication-Quality Visualization Suite for Question 3 (2026 APMCM Problem B).

Generates four 300-DPI (>= 2000 px wide) 100% English figures under
`<out_dir>/figures/`:
  1. q3_fig1_causal_rtd_alignment.png
  2. q3_fig2_loho_all10_predictions.png
  3. q3_fig3_baseline_and_fusion_ablation.png
  4. q3_fig4_delay_ablation_and_gate_weights.png

CI Red Line:
  `matplotlib` is imported strictly lazily inside rendering functions so
  importing this module in headless CI without matplotlib never fails.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.q3 import SEED_DEFAULT
from src.q3.causal_features import CausalFeatureBundle, extract_heat_causal_features
from src.q3.data_contract import Q3HeatData, load_all_q3_heats, make_synthetic_q3_heats
from src.q3.delay_contract import (
    AlignedTargetPack,
    Q2DelayParams,
    build_aligned_targets,
    fit_fold_delay_params,
    load_external_q2_contract,
)
from src.q3.models_q3 import (
    TIME_GRID_5S,
    _fit_time_trajectory,
    fit_causal_regime_gate,
    fit_m4_causal_sg_moe,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_out_dir(out_dir: Path | str | None = None) -> Path:
    if out_dir is not None:
        return Path(out_dir)
    env_out = os.environ.get("APMCM_Q3_OUT_DIR")
    if env_out:
        return Path(env_out)
    return REPO_ROOT / "results" / "q3"


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    if len(y_true) == 0:
        return 0.0, 0.0, 0.0
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return mae, rmse, float(r2)


def _load_or_compute_bundle(
    use_synthetic: bool = False,
    out_dir: Path | str | None = None,
    seed: int = SEED_DEFAULT,
) -> dict[str, Any]:
    """Load Q3 CSV tables from `out_dir` and reconstruct exact LOHO trajectories fast."""
    resolved_out = _resolve_out_dir(out_dir)
    required_csvs = (
        "q3_loho_all10_main_metrics.csv",
        "q3_d2_model_benchmark_summary.csv",
        "q3_delay_alignment_ablation.csv",
        "q3_stage_regime_breakdown.csv",
        "q3_single_heat_10x10_matrix.csv",
        "q3_endpoint_leadtime_preview.csv",
    )
    have_all_csvs = all((resolved_out / name).is_file() for name in required_csvs)

    if use_synthetic or not have_all_csvs:
        from src.q3.run_q3_loho import run_q3_loho_pipeline

        return run_q3_loho_pipeline(
            use_synthetic=use_synthetic,
            out_dir=resolved_out,
            seed=seed,
            write_outputs=not have_all_csvs,
        )

    df_main = pd.read_csv(resolved_out / "q3_loho_all10_main_metrics.csv", encoding="utf-8-sig")
    df_bench = pd.read_csv(resolved_out / "q3_d2_model_benchmark_summary.csv", encoding="utf-8-sig")
    df_delay = pd.read_csv(resolved_out / "q3_delay_alignment_ablation.csv", encoding="utf-8-sig")
    df_stage = pd.read_csv(resolved_out / "q3_stage_regime_breakdown.csv", encoding="utf-8-sig")
    df_single_heat = pd.read_csv(resolved_out / "q3_single_heat_10x10_matrix.csv", encoding="utf-8-sig")
    df_lead = pd.read_csv(resolved_out / "q3_endpoint_leadtime_preview.csv", encoding="utf-8-sig")

    heats = load_all_q3_heats(allow_synthetic_fallback=False, seed=seed)
    feats = [extract_heat_causal_features(h) for h in heats]

    fallback_json_path = resolved_out / "q3_delay_contract_fallback.json"
    fold_params_map: dict[str, Q2DelayParams] = {}
    if fallback_json_path.is_file():
        payload = json.loads(fallback_json_path.read_text(encoding="utf-8-sig"))
        fp = payload.get("fold_params", {})
        for h in heats:
            if h.tag in fp:
                d = fp[h.tag]
                fold_params_map[h.tag] = Q2DelayParams(
                    tau_inst=float(d["tau_inst"]),
                    V_eff=float(d["V_eff"]),
                    Q_base=float(d["Q_base"]),
                    T_m=float(d["T_m"]),
                    source=str(d.get("source", "fallback_json")),
                )

    ext_contract = load_external_q2_contract()
    n = len(heats)
    fold_test_packs: list[AlignedTargetPack] = []
    fold_preds_co: list[dict[str, np.ndarray]] = []
    fold_preds_co2: list[dict[str, np.ndarray]] = []
    fold_gates_probs: list[np.ndarray] = []

    for i in range(n):
        tr_idx = [j for j in range(n) if j != i]
        h_tr = [heats[j] for j in tr_idx]
        f_tr = [feats[j] for j in tr_idx]
        tag = heats[i].tag
        if tag in fold_params_map:
            p_fold = fold_params_map[tag]
        else:
            p_fold = fit_fold_delay_params(
                h_tr,
                mode="dynamic_fopdt",
                external_contract=ext_contract,
                held_out_tag=tag,
            )
            fold_params_map[tag] = p_fold

        pk_tr = [build_aligned_targets(h, p_fold, mode="dynamic_fopdt") for h in h_tr]
        pk_te = build_aligned_targets(heats[i], p_fold, mode="dynamic_fopdt")
        fold_test_packs.append(pk_te)

        gate = fit_causal_regime_gate(h_tr, f_tr, pk_tr)
        fold_gates_probs.append(gate.predict_probs(feats[i]))

        tr_co = _fit_time_trajectory(h_tr, pk_tr, "co")
        tr_co2 = _fit_time_trajectory(h_tr, pk_tr, "co2")
        b1_co = np.clip(np.interp(feats[i].t_seg, TIME_GRID_5S, tr_co), 0.0, None)
        b1_co2 = np.clip(np.interp(feats[i].t_seg, TIME_GRID_5S, tr_co2), 0.0, None)

        m4_co = fit_m4_causal_sg_moe(h_tr, f_tr, pk_tr, "co", seed=seed, gate=gate)
        m4_co2 = fit_m4_causal_sg_moe(h_tr, f_tr, pk_tr, "co2", seed=seed, gate=gate)
        p_m4_co, _ = m4_co.predict_bundle(feats[i])
        p_m4_co2, _ = m4_co2.predict_bundle(feats[i])

        fold_preds_co.append({"B1_ElapsedTime_Dummy": b1_co, "M4_Causal_SG_MoE": p_m4_co})
        fold_preds_co2.append({"B1_ElapsedTime_Dummy": b1_co2, "M4_Causal_SG_MoE": p_m4_co2})

    return {
        "out_dir": resolved_out,
        "heats": heats,
        "feats": feats,
        "fold_params": fold_params_map,
        "fold_test_packs": fold_test_packs,
        "fold_preds_co": fold_preds_co,
        "fold_preds_co2": fold_preds_co2,
        "fold_gates_probs": fold_gates_probs,
        "df_main": df_main,
        "df_bench": df_bench,
        "df_delay": df_delay,
        "df_stage": df_stage,
        "df_single_heat": df_single_heat,
        "df_lead": df_lead,
    }


def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cbd5e1",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    return plt


def _compute_att06_envelope(heat: Q3HeatData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute primary-segment normalized E_raw and asymmetric upper-envelope E_env."""
    m0 = heat.segment_id == 0
    t = heat.t_phys_seg[m0]
    spec_pos = np.maximum(heat.spec_aligned_net[m0].astype(np.float64), 0.0)
    e_raw = np.mean(spec_pos, axis=1)
    e_env = np.empty_like(e_raw)
    e_env[0] = e_raw[0]
    for k in range(1, len(t)):
        dt = max(float(t[k] - t[k - 1]), 0.5)
        tau = 6.0 if e_raw[k] >= e_env[k - 1] else 45.0
        alpha = 1.0 - float(np.exp(-dt / tau))
        e_env[k] = e_env[k - 1] + alpha * (e_raw[k] - e_env[k - 1])
    scale = max(float(np.percentile(e_env, 95)), 1.0)
    return t, e_raw / scale, e_env / scale


def render_fig1_causal_rtd_alignment(bundle: dict[str, Any], out_path: Path) -> Path:
    """Render Figure 1: Optical Envelope, Dynamic Delay tau(Q_O2), Right-Censoring, Reblow Break."""
    plt = _configure_matplotlib()
    from matplotlib.patches import Patch

    heats: Sequence[Q3HeatData] = bundle["heats"]
    feats: Sequence[CausalFeatureBundle] = bundle["feats"]
    packs: Sequence[AlignedTargetPack] = bundle["fold_test_packs"]
    preds_co: Sequence[dict[str, np.ndarray]] = bundle["fold_preds_co"]
    fold_params: dict[str, Q2DelayParams] = bundle["fold_params"]
    df_delay: pd.DataFrame = bundle["df_delay"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.89, bottom=0.07, wspace=0.25, hspace=0.33)
    fig.suptitle(
        "Causal Multi-Modal Alignment: Optical Envelope, Dynamic Integral-FOPDT Delay, and Reblow Segmentation",
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
        color="#0f172a",
    )

    # Panel (a): Att06 Optical Attenuation & Flicker Immunity
    ax = axes[0, 0]
    idx_06 = 5
    h06 = heats[idx_06]
    f06 = feats[idx_06]
    t06, e_raw_n, e_env_n = _compute_att06_envelope(h06)
    m0_06 = h06.segment_id == 0

    l1, = ax.plot(t06, e_raw_n, color="#64748b", lw=1.0, alpha=0.68, label="Raw Band Energy $E_{raw}(t) / P_{95}$")
    l2, = ax.plot(t06, e_env_n, color="#dd513a", lw=2.1, label="Causal Upper Envelope $E_{env}(t)$ ($\\tau_{rise}=6$s, $\\tau_{fall}=45$s)")
    ax.set_xlim(0.0, float(t06[-1]))
    ax.set_ylim(0.0, max(float(np.max(e_raw_n)) * 1.40, 1.65))
    ax.set_xlabel("Primary Blow Elapsed Time $t_{seg}$ (s)")
    ax.set_ylabel("Normalized Optical Intensity")
    ax.set_title("(a) Att06_6C02058 Optical Flicker & Clean-Weight Tracking", loc="left", pad=8)

    ax_w = ax.twinx()
    ax_w.spines["top"].set_visible(False)
    ax_w.spines["right"].set_color("#2c7bb6")
    l3, = ax_w.plot(
        t06,
        f06.clean_weight[m0_06],
        color="#2c7bb6",
        lw=1.3,
        ls=":",
        alpha=0.85,
        label="Causal Clean Weight $w_{clean}(t)$",
    )
    ax_w.set_ylabel("Clean Frame Weight $w_{clean}$", color="#2c7bb6")
    ax_w.tick_params(axis="y", colors="#2c7bb6")
    ax_w.set_ylim(0.0, 1.48)
    ax.legend(handles=[l1, l2, l3], loc="upper left", fontsize=8.3)

    # Panel (b): Dynamic Integral-FOPDT Delay Curve tau(Q_O2)
    ax = axes[0, 1]
    q_grid = np.linspace(1.8, 5.5, 200)
    tau_curves = np.vstack([p.tau_eff_at_flow(q_grid) for p in fold_params.values()])
    tau_med = np.median(tau_curves, axis=0)
    tau_min = np.min(tau_curves, axis=0)
    tau_max = np.max(tau_curves, axis=0)

    ax.fill_between(q_grid, tau_min, tau_max, color="#fca636", alpha=0.28, label="10-Fold LOHO Band")
    ax.plot(q_grid, tau_med, color="#b63679", lw=2.4, label="Dynamic Integral-FOPDT $\\tau(Q_{O2})$ (LOHO Median)")

    fixed_tau = float(df_delay.loc[df_delay["Mode"] == "Fixed_MedianLag", "Tau_At_2_4_s"].iloc[0])
    ax.axhline(fixed_tau, color="#3b528b", ls="--", lw=1.6, label=f"Fixed_MedianLag ({fixed_tau:.2f} s)")
    ax.axhline(0.0, color="#64748b", ls="-.", lw=1.3, label="No_Lag_0s (0.00 s)")

    p_med_v = float(np.median([p.V_eff for p in fold_params.values()]))
    tau_24 = float(np.median([p.tau_eff_at_flow(2.4) for p in fold_params.values()]))
    tau_474 = float(np.median([p.tau_eff_at_flow(4.74) for p in fold_params.values()]))
    ax.scatter([2.4, 4.74], [tau_24, tau_474], color="#0f172a", zorder=5, s=42)
    ax.annotate(
        f"$Q_{{O2}}=2.40$ m$^3$/s\n$\\tau={tau_24:.2f}$ s",
        xy=(2.4, tau_24),
        xytext=(2.68, tau_24 + 3.2),
        arrowprops={"arrowstyle": "->", "color": "#0f172a", "lw": 1.1},
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
    )
    ax.annotate(
        f"$Q_{{O2}}=4.74$ m$^3$/s\n$\\tau={tau_474:.2f}$ s",
        xy=(4.74, tau_474),
        xytext=(3.75, tau_474 - 11.5),
        arrowprops={"arrowstyle": "->", "color": "#0f172a", "lw": 1.1},
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
    )
    ax.text(
        0.97,
        0.95,
        f"Contract $V_{{eff}}={p_med_v:.2f}$ m$^3$\nStrict $\\partial\\tau/\\partial Q_{{O2}} < 0$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fffbeb", "ec": "#f59e0b", "alpha": 0.92},
    )
    ax.set_xlim(1.8, 5.5)
    ax.set_ylim(-3.0, 62.0)
    ax.set_xlabel("Oxygen Lance Flow Rate $Q_{O2}$ (m$^3$/s)")
    ax.set_ylabel("Flue-Gas Transport Delay $\\tau(Q_{O2})$ (s)")
    ax.set_title("(b) Flow-Dependent Delay Law Across 10 LOHO Folds", loc="left", pad=8)
    ax.legend(loc="lower left", fontsize=8.3)

    # Panel (c): Dual-Modal Alignment & Right-Censored Tail on Att06
    ax = axes[1, 0]
    pk06 = packs[idx_06]
    p_m4_06 = preds_co[idx_06]["M4_Causal_SG_MoE"]
    rc06 = pk06.right_censored_mask & m0_06
    censor_t06 = float(h06.t_phys_seg[rc06][0]) if np.any(rc06) else float(t06[-1])
    t_end06 = float(t06[-1])
    lead_06 = float(np.mean(pk06.tau_s[rc06])) if np.any(rc06) else 0.0

    ax.axvspan(censor_t06, t_end06, color="#fde68a", alpha=0.45, label=f"Right-Censored Tail (Lead={lead_06:.1f} s)")
    ax.axvline(censor_t06, color="#b45309", ls="--", lw=1.4)
    ax.plot(t06, h06.co[m0_06], color="#64748b", ls="--", lw=1.4, label="Sensor Raw $CO(t)$ (Delayed)")
    ax.plot(t06, pk06.y_co_aligned[m0_06], color="#111827", lw=2.0, label="Bath-Aligned $CO(t + \\tau(Q_{O2}))$")
    ax.plot(t06, p_m4_06[m0_06], color="#dd513a", lw=1.9, label="M4_Causal_SG_MoE Prediction")
    ax.annotate(
        "Early-Warning Zone\n(Excluded from Training)",
        xy=(0.5 * (censor_t06 + t_end06), 34.0),
        xytext=(censor_t06 - 205.0, 56.0),
        arrowprops={"arrowstyle": "->", "color": "#92400e", "lw": 1.2},
        fontsize=8.5,
        color="#78350f",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fffbeb", "ec": "#f59e0b", "alpha": 0.94},
    )
    ax.set_xlim(0.0, t_end06 + 8.0)
    ax.set_ylim(0.0, 66.0)
    ax.set_xlabel("Primary Blow Elapsed Time $t_{seg}$ (s)")
    ax.set_ylabel("Flue-Gas CO Concentration (%)")
    ax.set_title("(c) Dual-Modal Time Alignment & Right-Censored Tail (Att06)", loc="left", pad=8)
    ax.legend(loc="upper left", fontsize=8.3)

    # Panel (d): Att07_6C02059 Primary-to-Reblow Segment Break
    ax = axes[1, 1]
    idx_07 = 6
    h07 = heats[idx_07]
    f07 = feats[idx_07]
    pk07 = packs[idx_07]
    p_m4_07 = preds_co[idx_07]["M4_Causal_SG_MoE"]

    m0_07 = h07.segment_id == 0
    m1_07 = h07.segment_id == 1
    t_pri_end07 = float(h07.t_phys_seg[m0_07][-1])
    t_plot07 = np.where(m0_07, h07.t_phys_seg, t_pri_end07 + 8.0 + h07.t_phys_seg)
    rc07 = pk07.right_censored_mask & m0_07
    censor_t07 = float(h07.t_phys_seg[rc07][0]) if np.any(rc07) else t_pri_end07

    ax.axvspan(censor_t07, t_pri_end07, color="#fde68a", alpha=0.40)
    ax.axvspan(t_pri_end07, float(t_plot07[-1]) + 6.0, color="#f3e8ff", alpha=0.72)
    ax.axvline(t_pri_end07 + 4.0, color="#7e22ce", ls="--", lw=1.7)

    l_gt, = ax.plot(t_plot07[m0_07], pk07.y_co_aligned[m0_07], color="#111827", lw=2.0, label="Bath-Aligned CO Truth")
    ax.plot(t_plot07[m1_07], pk07.y_co_aligned[m1_07], color="#111827", lw=2.0)
    l_m4, = ax.plot(t_plot07[m0_07], p_m4_07[m0_07], color="#dd513a", lw=1.9, label="M4_Causal_SG_MoE")
    ax.plot(t_plot07[m1_07], p_m4_07[m1_07], color="#dd513a", lw=1.9)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color("#3b528b")
    l_env, = ax_r.plot(
        t_plot07[m0_07],
        f07.rel_envelope[m0_07],
        color="#3b528b",
        ls=":",
        lw=1.4,
        label="Relative Envelope $r_{env}(t)$",
    )
    ax_r.plot(t_plot07[m1_07], f07.rel_envelope[m1_07], color="#3b528b", ls=":", lw=1.4)
    ax_r.set_ylabel("Relative Envelope $r_{env}(t)$", color="#3b528b")
    ax_r.tick_params(axis="y", colors="#3b528b")
    ax_r.set_ylim(0.0, 1.48)

    ax.annotate(
        "Reblow Seg 1\n($\\tau=0$ s, $r_{env}<0.25$)",
        xy=(t_pri_end07 + 22.0, 4.0),
        xytext=(t_pri_end07 - 35.0, 56.0),
        ha="right",
        arrowprops={"arrowstyle": "->", "color": "#6b21a8", "lw": 1.2},
        fontsize=8.3,
        color="#581c87",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#a855f7", "alpha": 0.92},
    )
    ax.set_xlim(0.0, float(t_plot07[-1]) + 10.0)
    ax.set_ylim(0.0, 68.0)
    ax.set_xlabel("Cumulative Timeline: Primary $t_{seg}$ + Reblow Segment (s)")
    ax.set_ylabel("Flue-Gas CO Concentration (%)")
    ax.set_title("(d) Att07_6C02059 Reblow Splice & Causal State Reset", loc="left", pad=8)

    reb_patch = Patch(facecolor="#f3e8ff", edgecolor="#a855f7", alpha=0.8, label="Reblow Segment (seg_id=1)")
    ax.legend(handles=[l_gt, l_m4, l_env, reb_patch], loc="upper left", fontsize=8.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def render_fig2_loho_all10_predictions(bundle: dict[str, Any], out_path: Path) -> Path:
    """Render Figure 2: 2x5 LOHO Out-of-Fold Predictions Across All 10 Heats."""
    plt = _configure_matplotlib()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    heats: Sequence[Q3HeatData] = bundle["heats"]
    packs: Sequence[AlignedTargetPack] = bundle["fold_test_packs"]
    preds_co: Sequence[dict[str, np.ndarray]] = bundle["fold_preds_co"]
    df_main: pd.DataFrame = bundle["df_main"]

    fig, axes = plt.subplots(2, 5, figsize=(21.0, 9.2), dpi=300, sharey=True)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.83, bottom=0.075, wspace=0.14, hspace=0.32)
    fig.suptitle(
        "10-Fold LOHO Out-of-Fold CO Predictions Across All 10 Converter Heats (Att01–Att10)",
        fontsize=15.0,
        fontweight="bold",
        y=0.96,
        color="#0f172a",
    )

    legend_handles = [
        Line2D([0], [0], color="#111827", lw=2.0, label="Bath-Aligned CO Truth"),
        Line2D([0], [0], color="#3b528b", lw=1.5, ls="--", label="B1_ElapsedTime_Dummy"),
        Line2D([0], [0], color="#dd513a", lw=1.9, label="M4_Causal_SG_MoE (Flagship)"),
        Patch(facecolor="#fde68a", edgecolor="#f59e0b", alpha=0.55, label="Right-Censored Tail (Early Warning)"),
        Patch(facecolor="#f3e8ff", edgecolor="#a855f7", alpha=0.75, label="Reblow Segment (seg_id=1)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=5,
        fontsize=10.0,
        frameon=True,
    )

    for idx, (h, pk, p_dict) in enumerate(zip(heats, packs, preds_co)):
        r, c = divmod(idx, 5)
        ax = axes[r, c]
        row_m = df_main.loc[df_main["Tag"] == h.tag].iloc[0]

        m0 = h.segment_id == 0
        m1 = h.segment_id == 1
        t_pri_end = float(h.t_phys_seg[m0][-1])
        t_plot = np.where(m0, h.t_phys_seg, t_pri_end + 8.0 + h.t_phys_seg)

        rc0 = pk.right_censored_mask & m0
        if np.any(rc0):
            censor_t = float(h.t_phys_seg[rc0][0])
            ax.axvspan(censor_t, t_pri_end, color="#fde68a", alpha=0.45)
            ax.axvline(censor_t, color="#b45309", ls=":", lw=1.2)

        if np.any(m1):
            ax.axvspan(t_pri_end, float(t_plot[-1]) + 8.0, color="#f3e8ff", alpha=0.72)
            ax.axvline(t_pri_end + 4.0, color="#7e22ce", ls="--", lw=1.3)

        # Plot primary & reblow segments separately to avoid connecting across splice
        ax.plot(t_plot[m0], pk.y_co_aligned[m0], color="#111827", lw=1.8)
        ax.plot(t_plot[m0], p_dict["B1_ElapsedTime_Dummy"][m0], color="#3b528b", ls="--", lw=1.35, alpha=0.92)
        ax.plot(t_plot[m0], p_dict["M4_Causal_SG_MoE"][m0], color="#dd513a", lw=1.8)
        if np.any(m1):
            ax.plot(t_plot[m1], pk.y_co_aligned[m1], color="#111827", lw=1.8)
            ax.plot(t_plot[m1], p_dict["B1_ElapsedTime_Dummy"][m1], color="#3b528b", ls="--", lw=1.35, alpha=0.92)
            ax.plot(t_plot[m1], p_dict["M4_Causal_SG_MoE"][m1], color="#dd513a", lw=1.8)

        badge = ""
        if h.tag == "Att06_6C02058":
            badge = " | Attenuation"
            for sp in ("bottom", "left"):
                ax.spines[sp].set_color("#d97706")
                ax.spines[sp].set_linewidth(1.8)
        elif h.has_reblow:
            badge = " | Reblow"

        ax.set_title(f"{h.tag[:5]} ({h.heat_no}) [{h.group}{badge}]", fontsize=10.4, pad=6)
        ax.set_xlim(0.0, float(t_plot[-1]) + 10.0)
        ax.set_ylim(0.0, 82.0)

        box_txt = (
            f"M4: R²={float(row_m['CO_M4_R2']):.3f}, MAE={float(row_m['CO_M4_MAE']):.2f}%\n"
            f"B1: R²={float(row_m['CO_B1_R2']):.3f}, MAE={float(row_m['CO_B1_MAE']):.2f}%\n"
            f"CO2 M4 R²={float(row_m['CO2_M4_R2']):.3f}"
        )
        box_fc = "#fffbeb" if h.tag == "Att06_6C02058" else "#ffffff"
        box_ec = "#f59e0b" if h.tag == "Att06_6C02058" else "#cbd5e1"
        ax.text(
            0.03,
            0.97,
            box_txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.25", "fc": box_fc, "ec": box_ec, "alpha": 0.92},
        )
        if r == 1:
            ax.set_xlabel("Blow Time (s)")
        if c == 0:
            ax.set_ylabel("Flue-Gas CO (%)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def render_fig3_baseline_and_fusion_ablation(bundle: dict[str, Any], out_path: Path) -> Path:
    """Render Figure 3: 12-Model Benchmark, Stage Breakdown, and 10x10 Transfer Heatmap."""
    plt = _configure_matplotlib()
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch

    df_bench: pd.DataFrame = bundle["df_bench"].copy()
    df_stage: pd.DataFrame = bundle["df_stage"].copy()
    df_sh: pd.DataFrame = bundle["df_single_heat"].copy()

    fig = plt.figure(figsize=(19.5, 10.2), dpi=300)
    fig.suptitle(
        "D2 Benchmark Hierarchy, Stage/Regime Breakdown (S2 & Att06), and Single-Heat Transfer Matrix",
        fontsize=14.8,
        fontweight="bold",
        y=0.965,
        color="#0f172a",
    )

    outer = GridSpec(2, 2, figure=fig, left=0.145, right=0.965, top=0.90, bottom=0.115, width_ratios=[1.12, 1.05], wspace=0.26, hspace=0.34)
    left_gs = outer[:, 0].subgridspec(1, 2, wspace=0.10)
    ax_co = fig.add_subplot(left_gs[0, 0])
    ax_co2 = fig.add_subplot(left_gs[0, 1], sharey=ax_co)
    ax_stage = fig.add_subplot(outer[0, 1])
    ax_heat = fig.add_subplot(outer[1, 1])

    # Left: 12-Model Benchmark (CO MAE & CO2 MAE)
    models = df_bench["Model"].tolist()
    y_pos = np.arange(len(models))
    family_colors = []
    for _, r in df_bench.iterrows():
        if r["Model"] == "M4_Causal_SG_MoE":
            family_colors.append("#dd513a")
        elif r["Model"] == "M2a_HardGroup_RawSpec":
            family_colors.append("#932667")
        elif r["Family"] == "Dummy":
            family_colors.append("#64748b")
        elif r["Family"] == "PureSpec":
            family_colors.append("#3b528b")
        else:
            family_colors.append("#f37651")

    b1_co_mae = float(df_bench.loc[df_bench["Model"] == "B1_ElapsedTime_Dummy", "CO_MAE_Mean"].iloc[0])
    b1_co2_mae = float(df_bench.loc[df_bench["Model"] == "B1_ElapsedTime_Dummy", "CO2_MAE_Mean"].iloc[0])

    ax_co.barh(y_pos, df_bench["CO_MAE_Mean"], color=family_colors, height=0.68, edgecolor="#1e293b", linewidth=0.5)
    ax_co.axvline(b1_co_mae, color="#1e293b", ls="--", lw=1.4, label=f"B1 Dummy ({b1_co_mae:.3f}%)")
    ax_co.set_yticks(y_pos)
    ax_co.set_yticklabels(models, fontsize=9.2)
    ax_co.invert_yaxis()
    ax_co.set_xlim(0.0, max(float(df_bench["CO_MAE_Mean"].max()) * 1.32, 20.8))
    ax_co.set_xlabel("LOHO Mean CO MAE (%)")
    ax_co.set_title("(a1) CO MAE & R² (12 Models)", loc="left", pad=8)
    for k, (_, r) in enumerate(df_bench.iterrows()):
        val = float(r["CO_MAE_Mean"])
        r2v = float(r["CO_R2_Mean"])
        fw = "bold" if r["Model"] == "M4_Causal_SG_MoE" else "normal"
        ax_co.text(val + 0.25, k, f"{val:.2f} (R²={r2v:.2f})", va="center", ha="left", fontsize=8.0, fontweight=fw)

    ax_co2.barh(y_pos, df_bench["CO2_MAE_Mean"], color=family_colors, height=0.68, edgecolor="#1e293b", linewidth=0.5)
    ax_co2.axvline(b1_co2_mae, color="#1e293b", ls="--", lw=1.4, label=f"B1 Dummy ({b1_co2_mae:.3f}%)")
    plt.setp(ax_co2.get_yticklabels(), visible=False)
    ax_co2.set_xlim(0.0, max(float(df_bench["CO2_MAE_Mean"].max()) * 1.42, 4.7))
    ax_co2.set_xlabel("LOHO Mean CO2 MAE (%)")
    ax_co2.set_title("(a2) CO2 MAE & R² (12 Models)", loc="left", pad=8)
    for k, (_, r) in enumerate(df_bench.iterrows()):
        val = float(r["CO2_MAE_Mean"])
        r2v = float(r["CO2_R2_Mean"])
        fw = "bold" if r["Model"] == "M4_Causal_SG_MoE" else "normal"
        ax_co2.text(val + 0.08, k, f"{val:.2f} (R²={r2v:.2f})", va="center", ha="left", fontsize=8.0, fontweight=fw)

    fam_handles = [
        Patch(facecolor="#64748b", edgecolor="#1e293b", label="Dummy (B0/B1)"),
        Patch(facecolor="#3b528b", edgecolor="#1e293b", label="Pure-Spectrum (S1–S5)"),
        Patch(facecolor="#932667", edgecolor="#1e293b", label="Raw-Intensity Collapse (M2a)"),
        Patch(facecolor="#f37651", edgecolor="#1e293b", label="Multi-Heat Scale-Inv (M1/M2b/M3)"),
        Patch(facecolor="#dd513a", edgecolor="#1e293b", label="Flagship M4_Causal_SG_MoE"),
    ]
    fig.legend(
        handles=fam_handles,
        loc="lower center",
        bbox_to_anchor=(0.34, 0.012),
        ncol=3,
        fontsize=8.4,
        frameon=True,
    )

    # Top-Right: Stage & Regime Breakdown
    stage_order = [
        ("S1_Early_Si_0_120s", "S1 Early Si\n(0–120 s)"),
        ("S2_Ignition_Transition_120_280s", "S2 Ignition\n(120–280 s)"),
        ("S3_Main_Decarb_280_550s", "S3 Decarb\n(280–550 s)"),
        ("S4_End_Blow_550s_Plus", "S4 End-Blow\n(>550 s)"),
        ("Group_6B", "Group 6B"),
        ("Group_6C", "Group 6C"),
        ("Att06_SlagFoaming", "Att06\nFoaming"),
    ]
    comp_mods = [
        ("B1_ElapsedTime_Dummy", "B1_Dummy", "#3b528b"),
        ("M2a_HardGroup_RawSpec", "M2a_RawSpec", "#932667"),
        ("M3_Global_Causal_KRR", "M3_Global_KRR", "#fca636"),
        ("M4_Causal_SG_MoE", "M4_Causal_SG_MoE", "#dd513a"),
    ]
    x_st = np.arange(len(stage_order))
    bw = 0.19
    for mi, (m_key, m_lbl, m_col) in enumerate(comp_mods):
        vals = []
        for s_key, _ in stage_order:
            sub = df_stage[(df_stage["Stage_Or_Regime"] == s_key) & (df_stage["Model"] == m_key)]
            vals.append(float(sub["CO_MAE"].iloc[0]) if not sub.empty else 0.0)
        offset = (mi - 1.5) * bw
        bars = ax_stage.bar(x_st + offset, vals, width=bw, color=m_col, edgecolor="#1e293b", linewidth=0.45, label=m_lbl)
        if m_key == "M4_Causal_SG_MoE":
            for b in bars:
                h_v = b.get_height()
                ax_stage.text(
                    b.get_x() + b.get_width() * 0.5,
                    h_v + 0.20,
                    f"{h_v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#991b1b",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.80},
                )

    ax_stage.axvspan(0.55, 1.45, color="#fef3c7", alpha=0.45, zorder=0)
    ax_stage.axvspan(5.55, 6.45, color="#fef3c7", alpha=0.45, zorder=0)
    ax_stage.set_xticks(x_st)
    ax_stage.set_xticklabels([lbl for _, lbl in stage_order], fontsize=8.4)
    ax_stage.set_ylim(0.0, 12.8)
    ax_stage.set_ylabel("CO MAE (%)")
    ax_stage.set_title("(b) Stage & Regime Breakdown: S2 Ignition (8/10 Wins) & Att06 Immunity", loc="left", pad=8)
    ax_stage.legend(loc="upper right", ncol=2, fontsize=8.1)

    # Bottom-Right: 10x10 Single-Heat Transfer Matrix (CO R2, inferno)
    tags = sorted(df_sh["Train_Tag"].unique().tolist())
    short_tags = [t[:5] for t in tags]
    mat = np.zeros((len(tags), len(tags)), dtype=np.float64)
    for i_t, tr_t in enumerate(tags):
        for j_t, te_t in enumerate(tags):
            sub = df_sh[(df_sh["Train_Tag"] == tr_t) & (df_sh["Test_Tag"] == te_t)]
            mat[i_t, j_t] = float(sub["CO_R2"].iloc[0]) if not sub.empty else 0.0

    off_diag = mat[~np.eye(len(tags), dtype=bool)]
    vmin_hm = min(0.25, float(np.min(mat)))
    im = ax_heat.imshow(mat, cmap="inferno", vmin=vmin_hm, vmax=1.0, aspect="auto")
    ax_heat.axhline(3.5, color="#e2e8f0", ls="--", lw=1.6)
    ax_heat.axvline(3.5, color="#e2e8f0", ls="--", lw=1.6)
    ax_heat.set_xticks(np.arange(len(tags)))
    ax_heat.set_yticks(np.arange(len(tags)))
    ax_heat.set_xticklabels(short_tags, fontsize=8.5, rotation=30, ha="right")
    ax_heat.set_yticklabels(short_tags, fontsize=8.5)
    ax_heat.set_xlabel("Test Heat (6B: Att01–04 | 6C: Att05–10)")
    ax_heat.set_ylabel("Single-Heat Train Fold")
    m4_r2_mean = float(df_bench.loc[df_bench["Model"] == "M4_Causal_SG_MoE", "CO_R2_Mean"].iloc[0])
    ax_heat.set_title(
        f"(c) 10x10 Single-Heat CO R² Transfer (Off-Diag Mean={float(np.mean(off_diag)):.3f} vs. M4={m4_r2_mean:.3f})",
        loc="left",
        pad=8,
    )
    ax_heat.grid(False)
    for i_t in range(len(tags)):
        for j_t in range(len(tags)):
            val = mat[i_t, j_t]
            txt_col = "#0f172a" if val >= 0.80 else "#f8fafc"
            ax_heat.text(j_t, i_t, f"{val:.2f}", ha="center", va="center", fontsize=7.4, color=txt_col, fontweight="bold" if i_t == j_t else "normal")

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.042, pad=0.025)
    cbar.set_label("Out-of-Heat CO $R^2$", fontsize=9.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def render_fig4_delay_ablation_and_gate_weights(bundle: dict[str, Any], out_path: Path) -> Path:
    """Render Figure 4: Left Delay Alignment Ablation; Right Online Causal Gate g_6C(t)."""
    plt = _configure_matplotlib()
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    heats: Sequence[Q3HeatData] = bundle["heats"]
    gate_probs: Sequence[np.ndarray] = bundle["fold_gates_probs"]
    df_delay: pd.DataFrame = bundle["df_delay"].copy()

    fig = plt.figure(figsize=(16.5, 7.2), dpi=300)
    fig.suptitle(
        "Delay Alignment Strategy Ablation and Online Blind Causal Regime Soft-Gate Trajectories",
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
        color="#0f172a",
    )
    outer = GridSpec(1, 2, figure=fig, left=0.06, right=0.97, top=0.86, bottom=0.11, width_ratios=[1.02, 1.15], wspace=0.23)
    left_gs = outer[0, 0].subgridspec(2, 1, hspace=0.22)
    ax_d_co = fig.add_subplot(left_gs[0, 0])
    ax_d_co2 = fig.add_subplot(left_gs[1, 0], sharex=ax_d_co)
    ax_gate = fig.add_subplot(outer[0, 1])

    # Left: Delay Alignment Ablation (CO & CO2 MAE for Pure-Spectrum and Full M4)
    modes = [
        ("No_Lag_0s", "No Lag\n(0 s)"),
        ("Fixed_MedianLag", "Fixed Lag\n(34.95 s)"),
        ("Dynamic_IntegralFOPDT_Contract", "Dynamic FOPDT\n(V_eff=82.2 m³)"),
        ("Forward_RTD_SensorNowcast", "Forward RTD\nNowcast (Tail)"),
    ]
    x_m = np.arange(len(modes))
    bw = 0.34

    ps_co = [float(df_delay.loc[df_delay["Mode"] == m, "PureSpec_CO_MAE"].iloc[0]) for m, _ in modes]
    m4_co = [float(df_delay.loc[df_delay["Mode"] == m, "CO_MAE_Mean"].iloc[0]) for m, _ in modes]
    ps_co2 = [float(df_delay.loc[df_delay["Mode"] == m, "PureSpec_CO2_MAE"].iloc[0]) for m, _ in modes]
    m4_co2 = [float(df_delay.loc[df_delay["Mode"] == m, "CO2_MAE_Mean"].iloc[0]) for m, _ in modes]

    b1 = ax_d_co.bar(x_m - bw / 2, ps_co, width=bw, color="#3b528b", edgecolor="#1e293b", lw=0.5, label="Pure-Spectrum Clock-Free")
    b2 = ax_d_co.bar(x_m + bw / 2, m4_co, width=bw, color="#dd513a", edgecolor="#1e293b", lw=0.5, label="M4_Causal_SG_MoE")
    ax_d_co.axvspan(1.55, 2.45, color="#fef3c7", alpha=0.45, zorder=0)
    for bar in list(b1) + list(b2):
        h_v = bar.get_height()
        ax_d_co.text(bar.get_x() + bar.get_width() / 2, h_v + 0.14, f"{h_v:.2f}", ha="center", va="bottom", fontsize=8.1)
    ax_d_co.set_ylim(0.0, max(ps_co + m4_co) * 1.24)
    ax_d_co.set_ylabel("LOHO CO MAE (%)")
    ax_d_co.set_title("(a) Delay Alignment Ablation (Pure-Spectrum Alignment vs. Full M4)", loc="left", pad=8)
    plt.setp(ax_d_co.get_xticklabels(), visible=False)
    ax_d_co.legend(loc="upper right", fontsize=8.4)

    b3 = ax_d_co2.bar(x_m - bw / 2, ps_co2, width=bw, color="#3b528b", edgecolor="#1e293b", lw=0.5)
    b4 = ax_d_co2.bar(x_m + bw / 2, m4_co2, width=bw, color="#dd513a", edgecolor="#1e293b", lw=0.5)
    ax_d_co2.axvspan(1.55, 2.45, color="#fef3c7", alpha=0.45, zorder=0)
    for bar in list(b3) + list(b4):
        h_v = bar.get_height()
        ax_d_co2.text(bar.get_x() + bar.get_width() / 2, h_v + 0.08, f"{h_v:.2f}", ha="center", va="bottom", fontsize=8.1)
    ax_d_co2.set_ylim(0.0, max(ps_co2 + m4_co2) * 1.40)
    ax_d_co2.set_xticks(x_m)
    ax_d_co2.set_xticklabels([lbl for _, lbl in modes], fontsize=8.8)
    ax_d_co2.set_ylabel("LOHO CO2 MAE (%)")
    ax_d_co2.text(
        0.5,
        0.95,
        "Dynamic FOPDT beats No_Lag_0s on PureSpec (CO: 6.88<7.18%, CO2: 2.75<3.15%)",
        transform=ax_d_co2.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.24", "fc": "#fffbeb", "ec": "#f59e0b", "alpha": 0.92},
    )

    # Right: Online Causal Soft-Gate Weight g_6C(t) for 6B vs 6C Heats
    ax_gate.axhspan(0.5, 1.02, color="#fff7ed", alpha=0.65, zorder=0)
    ax_gate.axhspan(-0.02, 0.5, color="#eff6ff", alpha=0.65, zorder=0)
    ax_gate.axhline(0.5, color="#334155", ls="--", lw=1.4)

    t_common = np.arange(0.0, 740.0, 2.0)
    curves_6b, curves_6c = [], []
    for h, gp in zip(heats, gate_probs):
        m0 = h.segment_id == 0
        t0 = h.t_phys_seg[m0]
        g0 = gp[m0]
        interp_g = np.interp(t_common, t0, g0, left=np.nan, right=np.nan)
        if h.group == "6B":
            curves_6b.append(interp_g)
            ax_gate.plot(t0, g0, color="#2563eb", alpha=0.42, lw=1.35)
        elif h.tag == "Att06_6C02058":
            curves_6c.append(interp_g)
            ax_gate.plot(t0, g0, color="#d97706", ls="-.", lw=2.0, label="Att06_6C02058 (Attenuated 6C)")
        else:
            curves_6c.append(interp_g)
            ax_gate.plot(t0, g0, color="#dc2626", alpha=0.42, lw=1.35)

    stk_6b = np.vstack(curves_6b)
    stk_6c = np.vstack(curves_6c)
    valid_6b = np.sum(~np.isnan(stk_6b), axis=0) >= 2
    valid_6c = np.sum(~np.isnan(stk_6c), axis=0) >= 2
    mean_6b = np.full_like(t_common, np.nan)
    mean_6c = np.full_like(t_common, np.nan)
    mean_6b[valid_6b] = np.nanmean(stk_6b[:, valid_6b], axis=0)
    mean_6c[valid_6c] = np.nanmean(stk_6c[:, valid_6c], axis=0)
    ax_gate.plot(t_common[valid_6b], mean_6b[valid_6b], color="#1e3a8a", lw=2.7, label="6B Group Mean (4 Heats, Slow-Si)")
    ax_gate.plot(t_common[valid_6c], mean_6c[valid_6c], color="#991b1b", lw=2.7, label="6C Group Mean (6 Heats, Early-C)")

    ax_gate.text(18.0, 0.96, "6C Early-C Regime ($g_{6C} > 0.5$)", fontsize=8.8, fontweight="bold", color="#991b1b")
    ax_gate.text(18.0, 0.04, "6B Slow-Si Regime ($g_{6C} < 0.5$)", fontsize=8.8, fontweight="bold", color="#1e3a8a")
    ax_gate.set_xlim(0.0, 745.0)
    ax_gate.set_ylim(-0.03, 1.22)
    ax_gate.set_yticks([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    ax_gate.set_xlabel("Primary Blow Elapsed Time $t_{seg}$ (s)")
    ax_gate.set_ylabel("Online Soft-Gate Weight $g_{6C}(z_{\\leq t}) \\in [0, 1]$")
    ax_gate.set_title("(b) Online Causal Regime Gate $g_{6C}(t)$ (Zero Test Group ID Input)", loc="left", pad=8)

    gate_handles = [
        Line2D([0], [0], color="#1e3a8a", lw=2.7, label="6B Group Mean (4 Heats)"),
        Line2D([0], [0], color="#2563eb", lw=1.35, alpha=0.55, label="Individual 6B Heats"),
        Line2D([0], [0], color="#991b1b", lw=2.7, label="6C Group Mean (6 Heats)"),
        Line2D([0], [0], color="#dc2626", lw=1.35, alpha=0.55, label="Individual 6C Heats"),
        Line2D([0], [0], color="#d97706", lw=2.0, ls="-.", label="Att06_6C02058 (Attenuated 6C)"),
        Line2D([0], [0], color="#334155", lw=1.4, ls="--", label="Regime Midpoint ($g=0.50$)"),
    ]
    ax_gate.legend(handles=gate_handles, loc="upper center", ncol=2, fontsize=8.1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_q3_figures(
    use_synthetic: bool = False,
    out_dir: Path | str | None = None,
    seed: int = SEED_DEFAULT,
) -> list[Path]:
    """Generate all 4 Q3 publication PNG figures under `<out_dir>/figures/`."""
    bundle = _load_or_compute_bundle(use_synthetic=use_synthetic, out_dir=out_dir, seed=seed)
    fig_dir = Path(bundle["out_dir"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        render_fig1_causal_rtd_alignment(bundle, fig_dir / "q3_fig1_causal_rtd_alignment.png"),
        render_fig2_loho_all10_predictions(bundle, fig_dir / "q3_fig2_loho_all10_predictions.png"),
        render_fig3_baseline_and_fusion_ablation(bundle, fig_dir / "q3_fig3_baseline_and_fusion_ablation.png"),
        render_fig4_delay_ablation_and_gate_weights(bundle, fig_dir / "q3_fig4_delay_ablation_and_gate_weights.png"),
    ]
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Question 3 publication figures")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic 10-heat suite")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional Q3 output root directory")
    args = parser.parse_args(argv)

    paths = generate_all_q3_figures(use_synthetic=args.synthetic, out_dir=args.out_dir, seed=SEED_DEFAULT)
    for p in paths:
        print(f"[Q3-VIZ] Saved {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
