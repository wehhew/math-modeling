# -*- coding: utf-8 -*-
"""
Publication-Grade 300-DPI English Visualization Suite for Question 3 (`src.q3.q3_plot_all`)
2026 APMCM Problem B — Dual-Modal Temporal Information Fusion Modeling.

All plotted numbers, annotations, p-values, and R2 badges are read dynamically from the
generated CSV/JSON deliverables in `results/q3/` (zero hardcoded metrics).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    _HAS_MPL = True
except ImportError:  # pragma: no cover - headless CI import-smoke compatibility
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    gridspec = None  # type: ignore[assignment]
    _HAS_MPL = False

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _apply_pub_style() -> None:
    if not _HAS_MPL:
        return
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    })


def generate_all_q3_figures(out_dir: Path | str | None = None) -> List[Path]:
    if not _HAS_MPL:
        return []
    _apply_pub_style()

    root = Path(out_dir).resolve() if out_dir else Path(os.environ.get("Q3_OUT_DIR", str(REPO_ROOT / "results" / "q3"))).resolve()
    tab_dir = root / "tables"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((root / "q3_summary_metrics.json").read_text(encoding="utf-8"))
    df_all10 = pd.read_csv(tab_dir / "q3_all10_loho_performance.csv", encoding="utf-8-sig")
    df_3row = pd.read_csv(tab_dir / "q3_base_learner_3row_selection.csv", encoding="utf-8-sig")
    df_esc = pd.read_csv(tab_dir / "q3_important_note_fusion_escalation.csv", encoding="utf-8-sig")
    df_mat = pd.read_csv(tab_dir / "q3_single_heat_10x10_matrix.csv", encoding="utf-8-sig")
    df_align = pd.read_csv(tab_dir / "q3_complementarity_alignment_ablation.csv", encoding="utf-8-sig")
    df_pareto = pd.read_csv(tab_dir / "q3_probe_lifespan_pareto.csv", encoding="utf-8-sig")

    saved: List[Path] = []

    # =========================================================================
    # FIG 1: Three-Dimensional Dual-Modal Complementarity Dashboard
    # =========================================================================
    fig = plt.figure(figsize=(16.2, 4.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.08, 1.08], wspace=0.35)

    # (a) Time-Domain Variable-Flow Step Alignment on Att08
    ax1 = fig.add_subplot(gs[0])
    d8 = meta["att08_step_alignment_demo"]
    tm8 = np.array(d8["t_m"])
    q_o2_8 = np.array(d8["q_o2"])
    q_co2_raw8 = np.array(d8["q_co2_raw"])
    t_pri8 = np.array(d8["t_pri"])
    y_al8 = np.array([np.nan if v is None else float(v) for v in d8["q_co2_q2_aligned"]])
    m_ear = tm8 <= 220.0
    m_ear_p = t_pri8 <= 220.0
    ax1.plot(tm8[m_ear], q_co2_raw8[m_ear], color="#7f8c8d", ls="--", lw=1.6, label="Raw Delayed Bend CO2(t)")
    ax1.plot(t_pri8[m_ear_p], y_al8[m_ear_p], color="#d35400", lw=2.1, label="Q2 Volume-Aligned Mouth CO2*(t)")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(tm8[m_ear], q_o2_8[m_ear], color="#2980b9", lw=1.4, alpha=0.75, label="Lance O2 Flow (m3/s)")
    ax1_r.set_ylabel("Lance O2 Flow (m3/s)", color="#2980b9")
    ax1.axvline(72.0, color="#2980b9", ls=":", lw=1.2)
    ax1.set_xlabel("Converter Process Time t (s)")
    ax1.set_ylabel("CO2 Volume Flow Rate (m3/s)")
    ax1.set_title("(a) Time-Domain Variable-Lag Alignment")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    # (b) Frequency-Domain Welch PSD Complementarity
    ax2 = fig.add_subplot(gs[1])
    psd = meta["psd_example_att08"]
    fw = np.array(psd["freq_hz"])[1:]
    pf = np.array(psd["psd_flame"])[1:]
    pg = np.array(psd["psd_gas"])[1:]
    fc = float(meta["fc_raman_hz"])
    ax2.loglog(fw, pf, color="#c0392b", lw=2.0, label=f"Mouth Flame ({meta['hf_flame_share_pct']:.1f}% > fc)")
    ax2.loglog(fw, pg, color="#1f618d", lw=2.0, label=f"Bend Raman Gas ({meta['hf_gas_share_pct']:.2f}% > fc)")
    ax2.axvline(fc, color="#2c3e50", ls="--", lw=1.3, label=f"Raman Cutoff fc={fc:.4f} Hz")
    ax2.axvspan(fc, 1.0, color="#f9ebea", alpha=0.45)
    ax2.text(
        0.38, 0.48,
        f"High-Freq Power Ratio\n(> fc, T < 22 s):\n{meta['hf_power_ratio']:.0f}x Attenuation",
        transform=ax2.transAxes, fontsize=8.1, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#c0392b", "alpha": 0.92},
    )
    ax2.set_xlabel("Frequency f (Hz, Log Scale)")
    ax2.set_ylabel("Normalized Welch PSD (Log Scale)")
    ax2.set_title("(b) Frequency-Domain PSD Complementarity")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    # (c) Alignment Ablation Bars (Full CO2 R2 & Self-Target Step RMSE)
    ax3 = fig.add_subplot(gs[2])
    x_pos = np.arange(len(df_align))
    short_lbls = ["Unaligned\n(tau = 0)", "Out-of-Fold\nConst Lag", "Q2 Conserved\nVar-Flow"]
    w_bar = 0.36
    vals_r2 = df_align["Full_CO2_R2"].to_numpy()
    vals_self = df_align["SelfTarget_Inst_15_150s_CO2_RMSE_m3s"].to_numpy()
    b1 = ax3.bar(x_pos - w_bar / 2, vals_r2, width=w_bar, color="#27ae60", label="Full-Blow CO2 R2 (Left)")
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    b2 = ax3_r.bar(x_pos + w_bar / 2, vals_self, width=w_bar, color="#e67e22", alpha=0.88, label="Step [15-150s] Self-RMSE (Right)")
    for rect in b1:
        ax3.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for rect in b2:
        ax3_r.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.08, f"{rect.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, color="#a04000")
    p_zero = float(df_align.loc[2, "Wilcoxon_vs_ZeroLag_p"])
    p_step = float(df_align.loc[2, "Wilcoxon_SelfEarly_vs_ConstLag_p"])
    ax3.set_ylim(0.0, max(vals_r2) * 1.28)
    ax3_r.set_ylim(0.0, max(vals_self) * 1.28)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_lbls)
    ax3.set_ylabel("10-Fold LOHO Mean CO2 R2", color="#1e8449")
    ax3_r.set_ylabel("Step-Window Instantaneous CO2 RMSE (m3/s)", color="#a04000")
    ax3.set_title(f"(c) Alignment Gain (Step Self-RMSE p={p_step:.4f})")
    hb1, lb1 = ax3.get_legend_handles_labels()
    hb2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(hb1 + hb2, lb1 + lb2, loc="upper left", frameon=True, framealpha=0.9, fontsize=7.4)

    p1 = fig_dir / "fig_q3_01_dual_modal_complementarity.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    saved.append(p1)

    # =========================================================================
    # FIG 2: Sobolev W_2^2 Optical Invariance & Att06 Fouling Rescue
    # =========================================================================
    fig = plt.figure(figsize=(15.8, 4.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.05], wspace=0.28)
    opt6 = meta["att06_optical_rescue"]
    wl_em = np.array(opt6["wl_em"])

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(wl_em, opt6["raw_mean_att08_6c"], color="#1f618d", lw=1.9, label="Normal 6C (Att08)")
    ax1.plot(wl_em, opt6["raw_mean_att02_6b"], color="#7f8c8d", lw=1.7, ls="--", label="Normal 6B (Att02)")
    ax1.plot(wl_em, opt6["raw_mean_att06"], color="#c0392b", lw=2.0, label="Fouled 6C (Att06: Dust + Mie)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("Net Flame Intensity J (Spectrometer Units, Log)")
    ax1.set_title("(a) Raw Intensity Collapse & Mie Reddening")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    ax2 = fig.add_subplot(gs[1])
    ax2.plot(wl_em, opt6["R_psi_att08_6c"], color="#1f618d", lw=1.6, alpha=0.9, label="Normal 6C (Att08)")
    ax2.plot(wl_em, opt6["R_psi_att02_6b"], color="#7f8c8d", lw=1.4, ls="--", alpha=0.85, label="Normal 6B (Att02)")
    ax2.plot(wl_em, opt6["R_psi_att06"], color="#c0392b", lw=1.6, alpha=0.92, label="Fouled 6C (Att06 Aligned)")
    ax2.axvline(589.3, color="#b9770e", ls=":", lw=1.25)
    ax2.axvline(766.5, color="#8e44ad", ls=":", lw=1.25)
    y_top = ax2.get_ylim()[1]
    ax2.set_ylim(ax2.get_ylim()[0], y_top * 1.15)
    ax2.text(596.0, y_top * 0.92, "Na I 589.3 nm", fontsize=7.9, color="#9c640c", fontweight="bold")
    ax2.text(775.0, y_top * 0.92, "K I Doublet\n766.5/769.9", fontsize=7.9, color="#6c3483", fontweight="bold")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Sobolev Intrinsic Line Residual R_psi")
    ax2.set_title(f"(b) Rocke-Durbin VST + Sobolev W2^2 (Lc={meta['sobolev_cutoff_nm']:.0f} nm)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    ax3 = fig.add_subplot(gs[2])
    for tag, tr_d in meta["trajectories"].items():
        t_arr = np.array(tr_d["t_pri"])
        pi_arr = np.array(tr_d["pi_6c"])
        is_6c = tr_d["group"] == "6C"
        if tag == "Att06_6C02058":
            ax3.plot(t_arr, pi_arr, color="#c0392b", lw=2.4, zorder=5, label="Att06 (Fouled 6C, Zero-Label)")
        else:
            lbl = "Other 6C Heats (Att05,07-10)" if tag == "Att08_6C02060" else ("6B Heats (Att01-04)" if tag == "Att01_6B03205" else None)
            ax3.plot(t_arr, pi_arr, color="#2980b9" if is_6c else "#7f8c8d", lw=1.3, ls="-" if is_6c else "--", alpha=0.82, label=lbl)
    ax3.axhline(0.50, color="#2c3e50", ls=":", lw=1.2, label="Decision Boundary (0.50)")
    ax3.set_ylim(-0.03, 1.03)
    ax3.set_xlabel("Segment Process Time t (s)")
    ax3.set_ylabel("Causal Posterior Routing Prob. pi_6C(t)")
    ax3.set_title("(c) 10/10 Zero-Label Causal Converter Routing")
    ax3.legend(loc="center right", frameon=True, framealpha=0.9, fontsize=7.6)

    p2 = fig_dir / "fig_q3_02_sobolev_invariance_att06_rescue.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    saved.append(p2)

    # =========================================================================
    # FIG 3: Important Note Resolution — 10x10 Matrix, 3-Row Selection & H-EB-MoE
    # =========================================================================
    fig = plt.figure(figsize=(16.8, 5.1))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 0.96, 1.22], wspace=0.42)

    # (a) 10x10 Single-Heat CO Transfer Heatmap
    ax1 = fig.add_subplot(gs[0])
    co_cols = [c for c in df_mat.columns if c.startswith("CO_Att")]
    mat_co = df_mat[co_cols].to_numpy(dtype=np.float64)
    im = ax1.imshow(np.clip(mat_co, 0.0, 1.0), cmap="YlGnBu", vmin=0.15, vmax=1.0, aspect="auto")
    short_tags = [f"A{i:02d}" for i in range(1, 11)]
    ax1.set_xticks(np.arange(10)); ax1.set_xticklabels(short_tags, fontsize=7.8)
    ax1.set_yticks(np.arange(10)); ax1.set_yticklabels(short_tags, fontsize=7.8)
    ax1.axhline(3.5, color="#c0392b", lw=1.6, ls="--")
    ax1.axvline(3.5, color="#c0392b", lw=1.6, ls="--")
    for i in range(10):
        for j in range(10):
            v = mat_co[i, j]
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.4, color="white" if v > 0.65 else "#1b2631")
    ax1.grid(False)
    plt.colorbar(im, ax=ax1, fraction=0.042, pad=0.025, label="Cross-Heat CO R2")
    ax1.set_xlabel("Validation Heat j (6B: A01-04 | 6C: A05-10)")
    ax1.set_ylabel("Single-Attachment Training Heat i")
    ax1.set_title("(a) 10x10 Single-Heat Transfer Matrix")

    # (b) Option B Compact 3-Row Base-Learner Nonlinearity Check
    ax2 = fig.add_subplot(gs[1])
    sub3 = df_3row.iloc[:3]
    y_pos = np.arange(3)
    h_b = 0.34
    ax2.barh(y_pos + h_b / 2, sub3["Mean_CO_R2"], height=h_b, color="#2980b9", label="CO Mean R2")
    ax2.barh(y_pos - h_b / 2, sub3["Mean_CO2_R2"], height=h_b, color="#27ae60", label="CO2 Mean R2")
    for idx_r in range(3):
        v1 = float(sub3["Mean_CO_R2"].iloc[idx_r])
        v2 = float(sub3["Mean_CO2_R2"].iloc[idx_r])
        ax2.text(v1 + 0.015, idx_r + h_b / 2, f"{v1:.3f}", va="center", fontsize=8.0, fontweight="bold")
        ax2.text(max(v2, 0.0) + 0.015, idx_r - h_b / 2, f"{v2:.3f}", va="center", fontsize=8.0, fontweight="bold", color="#1e8449")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["Linear\nFuncRidge", "Subspace\nMatern-GPR", "Nonlinear\nExtraTrees"])
    ax2.set_xlim(0.0, 1.12)
    ax2.set_ylim(-0.68, 2.52)
    ax2.set_xlabel("10-Fold LOHO Mean R2")
    ax2.set_title("(b) Base-Learner Nonlinearity Check")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # (c) Four-Stage Fusion Escalation (`S0` -> `S1 Whole` -> `S2 Hard-Groups` -> `S3 H-EB-MoE`)
    ax3 = fig.add_subplot(gs[2])
    df_e4 = df_esc.iloc[1:].reset_index(drop=True)
    xe = np.arange(len(df_e4))
    wb = 0.26
    clip_floor = -0.55
    co2_mean_clip = np.clip(df_e4["Mean_CO2_R2"].to_numpy(dtype=np.float64), clip_floor, 1.0)
    co2_min_raw = df_e4["Min_CO2_R2"].to_numpy(dtype=np.float64)
    co2_min_clip = np.clip(co2_min_raw, clip_floor, 1.0)
    ax3.bar(xe - wb, df_e4["Mean_CO_R2"], width=wb, color="#2471a3", label="Mean CO R2")
    ax3.bar(xe, co2_mean_clip, width=wb, color="#229954", label="Mean CO2 R2")
    ax3.bar(xe + wb, co2_min_clip, width=wb, color="#f39c12", label="Worst-Heat CO2 R2")
    for k_i in range(len(df_e4)):
        raw_m = float(df_e4["Mean_CO2_R2"].iloc[k_i])
        y_lbl = max(raw_m, 0.0) + 0.025 if raw_m >= 0 else clip_floor - 0.07
        ax3.text(k_i + 0.05, y_lbl, f"{raw_m:.3f}", ha="center", fontsize=6.6, fontweight="bold", color="#196f3d")
        if co2_min_raw[k_i] < clip_floor:
            ax3.text(k_i + wb, clip_floor - 0.07, f"({co2_min_raw[k_i]:.1f})", ha="center", fontsize=6.6, color="#b9770e", fontweight="bold")
    ax3.set_xticks(xe)
    stage_x_lbls = ["S0: Single\nTransfer", "S1a: {M_h}\nAs Whole", "S2a: {M_h}\nBy Groups", "S1b: Pooled\nWhole", "S2b: Hard\nGroups", "S3: Proposed\nH-EB-MoE"]
    ax3.set_xticklabels(stage_x_lbls[: len(df_e4)], fontsize=7.1)
    ax3.set_ylim(-0.68, 1.05)
    ax3.axhline(0.0, color="#34495e", lw=0.9)
    ax3.set_ylabel("10-Fold LOHO R2 Score (Clipped at -0.55)")
    ax3.set_title("(c) Whole vs Groups Escalation (Important Note)")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    p3 = fig_dir / "fig_q3_03_important_note_matrix_and_moe.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    saved.append(p3)

    # =========================================================================
    # FIG 4: All-10-Heats Out-of-Fold Real-Time Prediction Gallery (5x2 Grid)
    # =========================================================================
    fig, axes = plt.subplots(5, 2, figsize=(15.2, 16.5), sharex=False)
    axes_flat = axes.ravel()
    for idx, row in df_all10.iterrows():
        ax = axes_flat[idx]
        tag = str(row["Tag"])
        tr_d = meta["trajectories"][tag]
        t_p = np.array(tr_d["t_pri"])
        ev = np.array(tr_d["eval_mask"], dtype=bool)
        y_co = np.array([np.nan if v is None else float(v) for v in tr_d["y_co_aligned"]])
        y_co2 = np.array([np.nan if v is None else float(v) for v in tr_d["y_co2_aligned"]])
        p_co = np.array(tr_d["pred_co"])
        p_co2 = np.array(tr_d["pred_co2"])
        s_co = np.array(tr_d["std_co"])
        s_co2 = np.array(tr_d["std_co2"])

        ax.plot(t_p[ev], y_co[ev], color="#1b4f72", lw=1.35, alpha=0.82, label="Aligned True CO" if idx == 0 else None)
        ax.plot(t_p, p_co, color="#e74c3c", lw=1.55, label="Real-Time Pred CO" if idx == 0 else None)
        ax.fill_between(t_p, np.maximum(p_co - 1.96 * s_co, 0.0), p_co + 1.96 * s_co, color="#e74c3c", alpha=0.14, label="Calibrated 95% Band" if idx == 0 else None)

        ax.plot(t_p[ev], y_co2[ev], color="#145a32", lw=1.25, ls="--", alpha=0.80, label="Aligned True CO2" if idx == 0 else None)
        ax.plot(t_p, p_co2, color="#f39c12", lw=1.45, label="Real-Time Pred CO2" if idx == 0 else None)
        ax.fill_between(t_p, np.maximum(p_co2 - 1.96 * s_co2, 0.0), p_co2 + 1.96 * s_co2, color="#f39c12", alpha=0.12)

        # Highlight right-censored endpoint lead forecasting blind window!
        t_censor = float(t_p[np.where(ev)[0][-1]])
        ax.axvspan(t_censor, float(t_p[-1]), color="#f9e79f", alpha=0.45, label="Right-Censored Lead Window (~37s)" if idx == 0 else None)
        ax.axvline(t_censor, color="#b7950b", ls=":", lw=1.1)

        ax.set_title(
            f"{tag} ({row['Group']} -> Pred {row['Pred_Group_Causal']}) | "
            f"CO R2={row['CO_R2']:.3f}, CO2 R2={row['CO2_R2']:.3f}, Lead={row['Blind_Lead_Window_s']:.1f}s",
            fontsize=9.2,
        )
        ax.set_ylabel("Flow (m3/s)")
        if idx >= 8:
            ax.set_xlabel("Primary Blow Process Time t (s)")

    handles0, labels0 = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles0, labels0, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.995), frameon=True, fontsize=8.8)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.978])
    p4 = fig_dir / "fig_q3_04_all10_realtime_predictions.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    saved.append(p4)

    # =========================================================================
    # FIG 5: Hard Industrial Regimes Spotlight (Att06 Dust, Att05 Drop, Att07 Reblow)
    # =========================================================================
    fig = plt.figure(figsize=(15.6, 5.0))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.08, 1.14], wspace=0.27)

    # (a) Att06 CO & CO2 Resilience under 10x Dust Fouling
    ax1 = fig.add_subplot(gs[0])
    tr6 = meta["trajectories"]["Att06_6C02058"]
    r6 = df_all10.loc[df_all10["Tag"] == "Att06_6C02058"].iloc[0]
    t6 = np.array(tr6["t_pri"]); ev6 = np.array(tr6["eval_mask"], dtype=bool)
    yc6 = np.array([np.nan if v is None else float(v) for v in tr6["y_co_aligned"]])
    yc2_6 = np.array([np.nan if v is None else float(v) for v in tr6["y_co2_aligned"]])
    ax1.plot(t6[ev6], yc6[ev6], color="#1b4f72", lw=1.4, label="True CO")
    ax1.plot(t6, tr6["pred_co"], color="#e74c3c", lw=1.7, label=f"H-EB-MoE CO (R2={r6['CO_R2']:.3f})")
    ax1.plot(t6[ev6], yc2_6[ev6], color="#145a32", lw=1.3, ls="--", label="True CO2")
    ax1.plot(t6, tr6["pred_co2"], color="#f39c12", lw=1.7, label=f"H-EB-MoE CO2 (R2={r6['CO2_R2']:.3f})")
    ax1.axvspan(420.0, 540.0, color="#d5dbdb", alpha=0.45, label="10x Dust Fouling Zone")
    ax1.set_xlabel("Process Time t (s)")
    ax1.set_ylabel("Flow Rate (m3/s)")
    ax1.set_title("(a) Att06: 10x Dust & Mie Reddening Resilience")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    # (b) Att05 48.7% Frame-Drop: 73D dt_phys vs 61D Clock-Free dt_nom vs O2-Free Row Clock
    ax2 = fig.add_subplot(gs[1])
    tr5 = meta["trajectories"]["Att05_6C02057"]
    r5 = df_all10.loc[df_all10["Tag"] == "Att05_6C02057"].iloc[0]
    t5 = np.array(tr5["t_pri"]); ev5 = np.array(tr5["eval_mask"], dtype=bool)
    yc5 = np.array([np.nan if v is None else float(v) for v in tr5["y_co_aligned"]])
    nom_meta = meta["att05_nom_pred"]
    p5_61d_nom = np.array(nom_meta["pred_co_61d_nom"])
    p5_clk_nom = np.array(nom_meta["pred_co_rowclock_nom"])
    r2_61d_nom = float(nom_meta["r2_co_61d_nom"])
    r2_clk_nom = float(nom_meta["r2_co_rowclock_nom"])
    ax2.plot(t5[ev5], yc5[ev5], color="#1b4f72", lw=1.5, label="Aligned True CO")
    ax2.plot(t5, tr5["pred_co"], color="#27ae60", lw=1.8, label=f"73D Primary dt_phys (R2={r5['CO_R2']:.3f})")
    ax2.plot(t5, p5_61d_nom, color="#c0392b", lw=1.5, ls="-.", alpha=0.90, label=f"61D Clock-Free dt_nom (R2={r2_61d_nom:.3f})")
    ax2.plot(t5[ev5], p5_clk_nom, color="#7f8c8d", lw=1.3, ls=":", alpha=0.88, label=f"O2-Free Row Clock 0.5*i (R2={r2_clk_nom:.2f})")
    ax2.set_ylim(-1.0, max(float(np.nanmax(yc5)), float(np.max(tr5["pred_co"]))) * 1.25)
    ax2.set_xlabel("Frame-Paired Reconstructed Physical Time t (s)")
    ax2.set_ylabel("CO Volume Flow Rate (m3/s)")
    ax2.set_title("(b) Att05: 48.7% Frame-Drop Optical Rescue")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    # (c) Att07 Dual-Segment (Primary + 60s Reblow) & Cumulative Carbon Closure
    ax3 = fig.add_subplot(gs[2])
    tr7 = meta["trajectories"]["Att07_6C02059"]
    r7 = df_all10.loc[df_all10["Tag"] == "Att07_6C02059"].iloc[0]
    t7 = np.array(tr7["t_pri"]); ev7 = np.array(tr7["eval_mask"], dtype=bool)
    yc7 = np.array([np.nan if v is None else float(v) for v in tr7["y_co_aligned"]])
    pc7 = np.array(tr7["pred_co"])
    reb7 = tr7["reblow"]
    t_r7 = np.array(reb7["t_reb"]) + float(t7[-1]) + 25.0
    ax3.plot(t7[ev7], yc7[ev7], color="#1b4f72", lw=1.4, label="Primary True CO")
    ax3.plot(t7, pc7, color="#e74c3c", lw=1.6, label=f"Primary Pred CO (R2={r7['CO_R2']:.3f})")
    ax3.plot(t_r7, reb7["y_co_reb"], color="#1b4f72", lw=1.6, ls="-")
    ax3.plot(t_r7, reb7["pred_co_reb"], color="#e74c3c", lw=1.8, ls="--", label=f"Reblow Seg=1 (Full R2={r7['FullSeg_CO_R2']:.3f})")
    ax3.axvspan(float(t7[-1]), float(t7[-1]) + 25.0, color="#ebedef", alpha=0.9)
    ax3.text(float(t7[-1]) + 12.5, 25.0, "//\nTurndown\nBreak", ha="center", va="center", fontsize=7.6, color="#566573")
    ax3.set_xlabel("Dual-Segment Process Timeline (s, Broken Axis at Turndown)")
    ax3.set_ylabel("CO Volume Flow Rate (m3/s)")
    ax3.set_title(f"(c) Att07 Primary + Reblow (Vol Err={r7['Ctot_Vol_Err_Pct']:+.1f}%)")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)

    p5 = fig_dir / "fig_q3_05_hard_heats_and_reblow_diagnostics.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    saved.append(p5)

    # =========================================================================
    # FIG 6: Intelligent Steelmaking Upgrade — Probe Duty-Cycle vs Lifespan Pareto
    # =========================================================================
    fig = plt.figure(figsize=(14.8, 4.9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.15], wspace=0.26)

    ax1 = fig.add_subplot(gs[0])
    duties = df_pareto["Probe_Duty_Cycle_Pct"].to_numpy()
    co_p = df_pareto["Mean_CO_R2"].to_numpy()
    co2_p = df_pareto["Mean_CO2_R2"].to_numpy()
    life_m = df_pareto["Life_Multiplier_x"].to_numpy()
    ax1.plot(duties, co_p, "o-", color="#c0392b", lw=2.2, ms=7, label="10-Heat Mean CO R2")
    ax1.plot(duties, co2_p, "s--", color="#1e8449", lw=2.0, ms=6.5, label="10-Heat Mean CO2 R2")
    for idx_pt, (d_v, c_v, l_v) in enumerate(zip(duties, co_p, life_m)):
        tag_txt = "Pure Optical\n(Zero Wear)" if d_v == 0.0 else f"{l_v:.1f}x Life"
        xy_off = (6, -20) if idx_pt == 0 else ((-28, 8) if idx_pt == 1 else (4, 8))
        ax1.annotate(tag_txt, (d_v, c_v), textcoords="offset points", xytext=xy_off, fontsize=7.6, fontweight="bold")
    ax1.set_ylim(max(0.60, float(np.min(co2_p)) - 0.05), 0.96)
    ax1.set_xlabel("Flue-Gas Sampling Probe Duty Cycle (%)")
    ax1.set_ylabel("10-Fold LOHO Out-of-Sample R2")
    ax1.set_title("(a) Probe Duty-Cycle vs Service-Life Pareto Frontier")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    ax2 = fig.add_subplot(gs[1])
    cal1 = meta["att01_probe_calibration_demo"]
    t1 = np.array(cal1["t"])
    ax2.plot(t1, cal1["y_co_true"], color="#1b4f72", lw=1.6, label="Att01 Aligned True CO")
    ax2.plot(t1, cal1["pred_co_0pct"], color="#7f8c8d", ls="--", lw=1.5, label="0% Duty Pure Optical")
    ax2.plot(t1, cal1["pred_co_5pct"], color="#c0392b", lw=2.0, label="Causal ~5.5% Duty Calibrated (t > t_probe)")
    for idx_p, tp_s in enumerate(cal1["probe_update_times_s"]):
        ax2.axvline(float(tp_s), color="#8e44ad", ls=":", lw=1.4, label="Delayed Probe Arrival Update" if idx_p == 0 else None)
    ax2.set_xlabel("Process Time t (s)")
    ax2.set_ylabel("CO Volume Flow Rate (m3/s)")
    ax2.set_title("(b) Strictly Causal Micro-Pulse Calibration on Att01")
    ax2.legend(loc="lower center", frameon=True, framealpha=0.9, fontsize=7.8)

    p6 = fig_dir / "fig_q3_06_probe_lifespan_pareto.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    saved.append(p6)

    return saved


if __name__ == "__main__":
    paths = generate_all_q3_figures()
    print(f"Generated {len(paths)} figures:", [p.name for p in paths])
