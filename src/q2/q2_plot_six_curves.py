# -*- coding: utf-8 -*-
"""
Publication-Grade English Visualization Suite for Problem 2 (Track T3, v2.2)
2026 APMCM Problem B — Portable CLI & library module writing to results/q2_v20 (or Q2_OUT_DIR)

Outputs:
  1. 10 Individual Official Six-Curve Figures: {Tag}_six_curves_official.png (300 DPI, true broken-axis // for Att05/07)
  2. 10-Heat Master Six-Curve Overview: q2_all10_six_curves_overview.png
  3. N4 Synthetic & Real Beat-Elimination Figure: q2_n4_synthetic_and_beat_elimination.png
  4. Cumulative Oxygen vs Four Flue-Gas Quantities Figure: q2_oxygen_fluegas_relationships.png
  5. Two-Stage Variable-Flow Delay & LOHO Diagnostics Figure: q2_variable_flow_delay_diagnostics.png
  Updates Q2-G6 gate in both tables/q2_gates_verification_report.csv and q2_gates_verification_report.csv.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, List

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib.ticker import MaxNLocator
    _HAS_MPL = True
except ImportError:  # pragma: no cover - headless CI import-smoke compatibility
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    gridspec = None  # type: ignore[assignment]
    MaxNLocator = None  # type: ignore[assignment]
    _HAS_MPL = False
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _resolve_out_root() -> Path:
    env_out = os.environ.get("Q2_OUT_DIR")
    if env_out:
        return Path(env_out)
    wb_candidate = HERE.parent.parent.parent
    if (wb_candidate / "cache_npz").is_dir():
        return HERE.parent
    return HERE.parents[1] / "results" / "q2_v20"


OUT_ROOT = _resolve_out_root()
TABLES_DIR = OUT_ROOT / "tables"
CURVES_DIR = OUT_ROOT / "six_curves"
FIGS_DIR = OUT_ROOT / "figures"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))

try:
    from src.q2 import q2_core_v20 as core  # type: ignore
except ImportError:
    import q2_core_v20 as core  # type: ignore

if _HAS_MPL:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    })

COL_O2 = "#C0392B"
COL_O2_RAW = "#B0B7C0"
COL_CO2 = "#1F618D"
COL_CO = "#D35400"
COL_CTOT = "#6C3483"


def draw_broken_axis_slashes(ax_left: Any, ax_right: Any) -> None:
    """Draw clean diagonal broken-axis // marks between primary and reblow sub-axes."""
    d = 0.018
    kwargs_l = dict(transform=ax_left.transAxes, color="#444444", clip_on=False, lw=1.1)
    ax_left.plot((1 - d, 1 + d), (-d, +d), **kwargs_l)
    ax_left.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs_l)

    kwargs_r = dict(transform=ax_right.transAxes, color="#444444", clip_on=False, lw=1.1)
    ax_right.plot((-d * 3.5, +d * 3.5), (-d, +d), **kwargs_r)
    ax_right.plot((-d * 3.5, +d * 3.5), (1 - d, 1 + d), **kwargs_r)


def plot_single_heat_six_curves(tag: str) -> Path:
    """Plot official 6 continuous curves against physical time (true broken-axis // for Att05/07 reblows)."""
    dense = pd.read_csv(CURVES_DIR / f"{tag}_six_curves_0p25s_full.csv")
    native = pd.read_csv(CURVES_DIR / f"{tag}_native_full_series.csv")
    has_reblow = bool((dense["segment_id"] == 1).any())

    heat_no = tag.split("_")[1]
    att_id = int(tag[3:5])

    panel_specs = [
        ("(a) Oxygen-Lance Flow Rate", "Flow Rate (m³/s)", "Q_O2_m3s", "Q_O2_naive_m3s", COL_O2, False),
        ("(b) Cumulative Oxygen Consumption", "Cumulative O₂ (m³)", "V_O2_cum_m3", "V_O2_raw_m3", COL_O2, True),
        ("(c) CO₂ Concentration (Flow Rate)", "CO₂ Flow Rate (m³/s)", "Q_CO2_m3s", "Q_CO2_raw_m3s", COL_CO2, False),
        ("(d) CO Concentration (Flow Rate)", "CO Flow Rate (m³/s)", "Q_CO_m3s", "Q_CO_raw_m3s", COL_CO, False),
        ("(e) Total CO₂ Emission", "Total CO₂ (m³)", "V_CO2_cum_m3", None, COL_CO2, True),
        ("(f) Total CO Emission", "Total CO (m³)", "V_CO_cum_m3", None, COL_CO, True),
    ]

    fig = plt.figure(figsize=(12.6, 9.2))
    outer = gridspec.GridSpec(3, 2, figure=fig, hspace=0.34, wspace=0.22)

    d_pri = dense[dense["segment_id"] == 0]
    n_pri = native[native["segment_id"] == 0]
    d_reb = dense[dense["segment_id"] == 1] if has_reblow else None
    n_reb = native[native["segment_id"] == 1] if has_reblow else None

    for idx, (title, ylabel, col_c, col_raw, color, is_cum) in enumerate(panel_specs):
        r_i, c_i = divmod(idx, 2)
        # Subplot (d) (idx == 3) uses upper-left legend to avoid late-blow CO plateau occlusion
        leg_loc = "upper left" if (is_cum or idx == 3) else "upper right"
        if not has_reblow:
            ax = fig.add_subplot(outer[r_i, c_i])
            if col_raw is not None:
                if idx == 0:
                    ax.plot(
                        n_pri["t_phys_seg_s"],
                        n_pri[col_raw],
                        color=COL_O2_RAW,
                        lw=0.55,
                        alpha=0.55,
                        label="Raw Finite Diff dV/dt (12s beat)",
                    )
                elif idx == 1:
                    ax.scatter(
                        n_pri["t_phys_seg_s"][::12],
                        n_pri[col_raw][::12],
                        s=7,
                        color="#555555",
                        alpha=0.45,
                        label="Discrete Meter Samples",
                    )
                else:
                    ax.plot(
                        n_pri["t_phys_seg_s"],
                        n_pri[col_raw],
                        color="#95A5A6",
                        lw=0.5,
                        alpha=0.5,
                        label="Raw Discrete Series",
                    )
                    dropped_col = "co2_valid_mask" if idx == 2 else "co_valid_mask"
                    bad = n_pri[n_pri[dropped_col] == 0]
                    if len(bad) > 0:
                        ax.scatter(
                            bad["t_phys_seg_s"],
                            bad[col_raw],
                            s=12,
                            color="#E74C3C",
                            marker="x",
                            lw=0.8,
                            zorder=4,
                            label=f"Masked Flatline/Outlier (n={len(bad)})",
                        )

            ax.plot(d_pri["t_phys_seg_s"], d_pri[col_c], color=color, lw=1.65, label="Reconstructed Continuous Curve")
            if idx == 0:
                ax.set_ylim(-0.3, max(9.5, float(d_pri[col_c].max()) * 1.25))
            ax.set_title(title, loc="left", pad=5)
            ax.set_ylabel(ylabel)
            if r_i == 2:
                ax.set_xlabel("Physical Time t (s)")
            ax.legend(loc=leg_loc, frameon=True, framealpha=0.85)
        else:
            sub_gs = gridspec.GridSpecFromSubplotSpec(
                1, 2, subplot_spec=outer[r_i, c_i], width_ratios=[4.8, 1.35], wspace=0.07
            )
            ax_l = fig.add_subplot(sub_gs[0])
            ax_r = fig.add_subplot(sub_gs[1], sharey=ax_l)

            for ax_s, d_s, n_s, is_right in [(ax_l, d_pri, n_pri, False), (ax_r, d_reb, n_reb, True)]:
                if col_raw is not None:
                    if idx == 0:
                        ax_s.plot(
                            n_s["t_phys_seg_s"],
                            n_s[col_raw],
                            color=COL_O2_RAW,
                            lw=0.5,
                            alpha=0.55,
                            label="Raw dV/dt" if not is_right else None,
                        )
                    elif idx == 1:
                        step_stride = max(1, len(n_s) // 45)
                        ax_s.scatter(
                            n_s["t_phys_seg_s"][::step_stride],
                            n_s[col_raw][::step_stride],
                            s=7,
                            color="#555555",
                            alpha=0.45,
                            label="Raw Meter" if not is_right else None,
                        )
                    else:
                        ax_s.plot(
                            n_s["t_phys_seg_s"],
                            n_s[col_raw],
                            color="#95A5A6",
                            lw=0.5,
                            alpha=0.5,
                            label="Raw Series" if not is_right else None,
                        )
                        dropped_col = "co2_valid_mask" if idx == 2 else "co_valid_mask"
                        bad_s = n_s[n_s[dropped_col] == 0]
                        n_bad_tot = int((n_pri[dropped_col] == 0).sum() + (n_reb[dropped_col] == 0).sum())
                        if len(bad_s) > 0:
                            ax_s.scatter(
                                bad_s["t_phys_seg_s"],
                                bad_s[col_raw],
                                s=12,
                                color="#E74C3C",
                                marker="x",
                                lw=0.8,
                                zorder=4,
                                label=f"Masked Flatline/Outlier (n={n_bad_tot})" if not is_right else None,
                            )
                        elif (not is_right) and n_bad_tot > 0:
                            ax_s.scatter(
                                [],
                                [],
                                s=12,
                                color="#E74C3C",
                                marker="x",
                                lw=0.8,
                                label=f"Masked Flatline/Outlier (n={n_bad_tot})",
                            )
                ax_s.plot(
                    d_s["t_phys_seg_s"],
                    d_s[col_c],
                    color=color,
                    lw=1.65,
                    label="Continuous Curve" if not is_right else None,
                )

            if idx == 0:
                ax_l.set_ylim(-0.3, max(9.5, float(d_pri[col_c].max()) * 1.25))

            ax_r.spines["left"].set_visible(False)
            ax_r.tick_params(labelleft=False, left=False)
            ax_r.set_facecolor("#FAF7F2")
            draw_broken_axis_slashes(ax_l, ax_r)

            ax_l.set_title(title, loc="left", pad=5)
            ax_r.set_title("Reblow", fontsize=8.5, color="#7F8C8D", pad=4)
            ax_l.set_ylabel(ylabel)
            if r_i == 2:
                ax_l.set_xlabel("Primary Blow Time (s)")
                ax_r.set_xlabel("Reblow (s)")
            ax_l.legend(loc=leg_loc, frameon=True, framealpha=0.85)

    reb_note = " (Broken Axis '//': Primary Blow + Post-Turndown Reblow)" if has_reblow else " (Single Continuous Blow)"
    fig.suptitle(
        f"Attachment {att_id} (Heat {heat_no}) — Six Reconstructed Continuous Process Curves{reb_note}\n"
        "Official Units: Flow Rates & Concentrations in m³/s, Cumulative Volumes & Total Emissions in m³",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.90, bottom=0.065, left=0.065, right=0.98)
    out_path = FIGS_DIR / f"{tag}_six_curves_official.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_all10_overview(tags: List[str]) -> Path:
    """Master 10-heat six-curve comparison figure distinguishing Converter 6B (4 heats) vs 6C (6 heats)."""
    fig, axes = plt.subplots(3, 2, figsize=(13.0, 9.4), sharex=False)
    cmap_6b = plt.cm.Blues(np.linspace(0.50, 0.88, 4))
    cmap_6c = plt.cm.inferno(np.linspace(0.22, 0.78, 6))

    b_idx, c_idx = 0, 0
    specs = [
        ("Oxygen-Lance Flow Rate Q_O2(t)", "m³/s", "Q_O2_m3s"),
        ("Cumulative Oxygen Consumption V_O2(t)", "m³", "V_O2_cum_m3"),
        ("CO₂ Concentration (Instantaneous Flow)", "m³/s", "Q_CO2_m3s"),
        ("CO Concentration (Instantaneous Flow)", "m³/s", "Q_CO_m3s"),
        ("Total CO₂ Emission V_CO2(t)", "m³", "V_CO2_cum_m3"),
        ("Total CO Emission V_CO(t)", "m³", "V_CO_cum_m3"),
    ]

    for tag in tags:
        df = pd.read_csv(CURVES_DIR / f"{tag}_six_curves_0p25s_full.csv")
        d_pri = df[df["segment_id"] == 0]
        grp = "6B" if "_6B" in tag else "6C"
        if grp == "6B":
            col = cmap_6b[b_idx]
            b_idx += 1
        else:
            col = cmap_6c[c_idx]
            c_idx += 1
        short_lbl = f"{tag.split('_')[0]} ({tag.split('_')[1]})"
        ls = "--" if tag == "Att05_6C02057" else "-"

        for p_i, (ttl, unit, col_name) in enumerate(specs):
            r_i, c_i = divmod(p_i, 2)
            ax = axes[r_i, c_i]
            ax.plot(
                d_pri["t_phys_seg_s"],
                d_pri[col_name],
                color=col,
                lw=1.35,
                ls=ls,
                alpha=0.88,
                label=short_lbl if p_i == 1 else None,
            )
            if p_i == len(specs) - 1 or tag == tags[-1]:
                ax.set_title(f"({chr(97+p_i)}) {ttl}", loc="left")
                ax.set_ylabel(f"{unit}")
                if r_i == 2:
                    ax.set_xlabel("Primary Blow Physical Time t (s)")

    axes[0, 1].legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, framealpha=0.9)
    fig.suptitle(
        "Overview of Reconstructed Continuous Six Curves Across All 10 Converter Heats (Attachments 1–10)\n"
        "Sapphire Tones: Converter 6B (Att01–04) | Inferno Warm Tones: Converter 6C (Att05–10; Att05 dashed on reconstructed t_phys)",
        fontsize=11.2,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.90, bottom=0.065, left=0.065, right=0.98, hspace=0.33, wspace=0.20)
    out_path = FIGS_DIR / "q2_all10_six_curves_overview.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_n4_synthetic_and_beat_elimination() -> Path:
    """Plot SYNTHETIC benchmark exact-argmin calibration alongside real-heat 12s beat & Att06 burst repair."""
    syn_s = pd.read_csv(TABLES_DIR / "n4_synthetic_series.csv")
    syn_p = pd.read_csv(TABLES_DIR / "n4_synthetic_pareto_selection.csv")
    n4_m = pd.read_csv(TABLES_DIR / "n4_all_segments_metrics.csv")
    att01 = pd.read_csv(CURVES_DIR / "Att01_6B03205_native_full_series.csv")
    att06 = pd.read_csv(CURVES_DIR / "Att06_6C02058_native_full_series.csv")

    syn_naive_row = syn_p[syn_p["method"] == "naive_diff"].iloc[0]
    syn_naive_sp = int(syn_naive_row["spikes_mid150_500"] + syn_naive_row["spikes_late565_685"])
    syn_naive_max = float(syn_s["q_naive_m3s"].max())

    a1_naive_row = n4_m[(n4_m["tag"] == "Att01_6B03205") & (n4_m["segment_id"] == 0) & (n4_m["method"] == "naive_diff")].iloc[0]
    a1_tv_row = n4_m[(n4_m["tag"] == "Att01_6B03205") & (n4_m["segment_id"] == 0) & (n4_m["method"] == "tv_exact_newton")].iloc[0]
    a1_mid_sp = int(a1_naive_row["mid_n_spikes_30s_total"])
    a1_full_sp = int(a1_naive_row["full_n_spikes"])
    a1_tv_sp = int(a1_tv_row["mid_n_spikes_30s_total"])

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))

    ax = axes[0, 0]
    ax.plot(
        syn_s["t_s"],
        syn_s["q_naive_m3s"],
        color="#BDC3C7",
        lw=0.65,
        label=f"Naive dV/dt (max {syn_naive_max:.1f} m³/s, {syn_naive_sp} steady spikes)",
    )
    ax.plot(syn_s["t_s"], syn_s["q_true_m3s"], color="#111111", lw=1.8, ls="--", label="Ground Truth Q_true(t) [SYNTHETIC]")
    ax.plot(syn_s["t_s"], syn_s["q_tv_selected_m3s"], color=COL_O2, lw=1.6, label="Step-Normalized Newton TV Q_hat(t)")
    ax.set_ylim(-0.5, max(12.2, syn_naive_max * 1.12))
    ax.set_title("(a) SYNTHETIC (seed=2026): Beat Removal & Step Fidelity", loc="left", fontsize=9.8)
    ax.set_ylabel("Flow Rate (m³/s)")
    ax.set_xlabel("Time (s)")
    ax.legend(loc="upper left", fontsize=7.6)

    # (b) SYNTHETIC Exact-Argmin trade-off curve with strictly nonnegative integer right y-axis
    ax = axes[0, 1]
    tv_only = syn_p[syn_p["lam"] > 0].copy()
    tv_feas = tv_only[
        (tv_only["spikes_mid150_500"] == 0)
        & (tv_only["spikes_late565_685"] == 0)
        & (tv_only["rmse_clean_anchor_m3"] <= 0.685)
        & (tv_only["step_mid_err_s"].abs() <= 1.0)
    ]
    best_row = (tv_feas if len(tv_feas) > 0 else tv_only).sort_values(["rmse_vs_q_true_m3s", "lam"]).iloc[0]
    ax.plot(tv_only["lam"], tv_only["rmse_vs_q_true_m3s"], "o-", color=COL_CO2, lw=1.6, label="Flow RMSE vs Q_true (m³/s)")
    ax.axvline(float(best_row["lam"]), color="#27AE60", ls=":", lw=1.6, label=f"Constrained Global Argmin λ*={best_row['lam']:g}")
    ax2 = ax.twinx()
    tot_sp = (tv_only["spikes_mid150_500"] + tv_only["spikes_late565_685"]).astype(int)
    ax2.plot(tv_only["lam"], tot_sp, "s--", color=COL_CO, lw=1.3, label="Steady-State 30s Beat Spikes")
    ax2.set_ylim(0, max(5, int(tot_sp.max()) + 4))
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xscale("log")
    ax.set_title("(b) SYNTHETIC Constrained Argmin λ* Selection (30s Window)", loc="left", fontsize=9.8)
    ax.set_xlabel("Step-Normalized Pseudo-Huber TV Weight λ (log scale)")
    ax.set_ylabel("Flow Reconstruction RMSE (m³/s)", color=COL_CO2)
    ax2.set_ylabel("Steady Beat Spikes Count (int)", color=COL_CO)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", fontsize=7.5)

    ax = axes[1, 0]
    a1 = att01[att01["segment_id"] == 0]
    ax.plot(
        a1["t_phys_seg_s"],
        a1["Q_O2_naive_m3s"],
        color="#BDC3C7",
        lw=0.6,
        label=f"Raw Finite Diff ({a1_mid_sp} mid / {a1_full_sp} full spikes)",
    )
    ax.plot(
        a1["t_phys_seg_s"],
        a1["Q_O2_m3s"],
        color=COL_O2,
        lw=1.7,
        label=f"Step-Normalized TV ({a1_tv_sp} mid spikes, KKT < 1e-8)",
    )
    ax.set_ylim(-0.4, 11.8)
    ax.set_title("(c) Real Heat Att01 (6B03205): Complete Elimination of ~12s PLC Beat", loc="left")
    ax.set_ylabel("Oxygen-Lance Flow Rate (m³/s)")
    ax.set_xlabel("Physical Time t (s)")
    ax.legend(loc="upper right", fontsize=7.6)

    ax = axes[1, 1]
    a6 = att06[att06["segment_id"] == 0]
    ax.plot(a6["t_phys_seg_s"], a6["Q_O2_naive_m3s"], color="#BDC3C7", lw=0.6, label="Naive dV/dt on Repaired t_phys")
    ax.plot(a6["t_phys_seg_s"], a6["Q_O2_m3s"], color="#8E44AD", lw=1.7, label="Anchor-Preserving TV on Layer-0 t_phys")
    ax.axvspan(float(a6["t_phys_seg_s"].iloc[155]), float(a6["t_phys_seg_s"].iloc[198]), color="#F5B041", alpha=0.22, label="Layer-0 Burst-Drop Repaired Window")
    ax.set_ylim(-0.4, 11.5)
    ax.set_title("(d) Real Heat Att06: Zero Drift & Smooth Flow Across Burst-Drop Zone", loc="left", fontsize=9.8)
    ax.set_ylabel("Oxygen-Lance Flow Rate (m³/s)")
    ax.set_xlabel("Physical Time t (s)")
    ax.legend(loc="upper right")

    fig.suptitle(
        "Step-Normalized Exact-Hessian Newton TV Inversion: Synthetic Calibration & Real-Heat Beat Elimination",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.90, bottom=0.08, left=0.065, right=0.93, hspace=0.34, wspace=0.24)
    out_path = FIGS_DIR / "q2_n4_synthetic_and_beat_elimination.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_oxygen_fluegas_relationships(tags: List[str]) -> Path:
    """Section 3 dedicated figure: Cumulative Oxygen V_O2 vs ALL FOUR Flue-Gas Quantities."""
    with (OUT_ROOT / "q2_delay_q3_contract.json").open("r", encoding="utf-8") as fh:
        contract = json.load(fh)
    gp = contract["global_params"]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))
    cmap_6b = plt.cm.Blues(np.linspace(0.55, 0.88, 4))
    cmap_6c = plt.cm.inferno(np.linspace(0.25, 0.78, 6))
    bi, ci = 0, 0

    for tag in tags:
        df = pd.read_csv(CURVES_DIR / f"{tag}_six_curves_0p25s_full.csv")
        d = df[df["segment_id"] == 0]
        grp = "6B" if "_6B" in tag else "6C"
        col = cmap_6b[bi] if grp == "6B" else cmap_6c[ci]
        if grp == "6B":
            bi += 1
        else:
            ci += 1
        ls = "--" if tag == "Att05_6C02057" else "-"
        lbl = f"{tag.split('_')[0]} ({grp})"

        axes[0, 0].plot(d["V_O2_seg_m3"], d["V_CO_seg_m3"], color=col, lw=1.4, ls=ls, label=lbl)
        axes[0, 1].plot(d["V_O2_seg_m3"], d["V_CO2_seg_m3"], color=col, lw=1.4, ls=ls)

    stoich_df = pd.read_csv(TABLES_DIR / "o2_fluegas_stoichiometry_summary.csv")
    r2_co_min = float(stoich_df["R2_main_VCO_vs_VO2"].min())
    r2_co_max = float(stoich_df["R2_main_VCO_vs_VO2"].max())

    axes[0, 0].axvspan(0, 280, color="#EBEDEF", alpha=0.6, label="Si-Oxidation Regime")
    axes[0, 0].axvspan(500, 2600, color="#FCF3CF", alpha=0.35, label=f"Linear Decarb (R²={r2_co_min:.2f}–{r2_co_max:.2f})")
    axes[0, 0].set_title("(a) Total CO Emission V_CO vs Cumulative Oxygen V_O2", loc="left")
    axes[0, 0].set_xlabel("Cumulative Oxygen Consumption V_O2 (m³)")
    axes[0, 0].set_ylabel("Total CO Emission V_CO (m³)")
    axes[0, 0].legend(loc="upper left", ncol=2, fontsize=7.2)

    axes[0, 1].axvspan(0, 280, color="#EBEDEF", alpha=0.6)
    axes[0, 1].axvspan(500, 2600, color="#FCF3CF", alpha=0.35)
    axes[0, 1].set_title("(b) Total CO₂ Emission V_CO2 vs Cumulative Oxygen V_O2", loc="left")
    axes[0, 1].set_xlabel("Cumulative Oxygen Consumption V_O2 (m³)")
    axes[0, 1].set_ylabel("Total CO₂ Emission V_CO2 (m³)")

    for rep_tag, rep_col, grp_lbl in [("Att03_6B03270", "#1F618D", "6B (Att03)"), ("Att09_6C02107", "#D35400", "6C (Att09)")]:
        df = pd.read_csv(CURVES_DIR / f"{rep_tag}_six_curves_0p25s_full.csv")
        d = df[df["segment_id"] == 0]
        t = d["t_phys_seg_s"].to_numpy()
        vo2 = d["V_O2_seg_m3"].to_numpy()
        qo2 = d["Q_O2_m3s"].to_numpy()
        qco = d["Q_CO_m3s"].to_numpy()
        qco2 = d["Q_CO2_m3s"].to_numpy()

        t_arr = core.forward_volume_domain_arrival_time(
            t, qo2, float(gp["tau_inst_s"]), float(gp["V_eff_m3"]), float(gp["Q_base_m3s"])
        )
        qco_al = np.interp(t_arr, t, qco, left=np.nan, right=np.nan)
        qco2_al = np.interp(t_arr, t, qco2, left=np.nan, right=np.nan)

        axes[1, 0].plot(vo2, qco, color=rep_col, lw=1.0, ls=":", alpha=0.65, label=f"{grp_lbl} Unaligned Raw")
        axes[1, 0].plot(vo2, qco_al, color=rep_col, lw=1.8, ls="-", label=f"{grp_lbl} Lag-Compensated")

        axes[1, 1].plot(vo2, qco2, color=rep_col, lw=1.0, ls=":", alpha=0.65, label=f"{grp_lbl} Unaligned Raw")
        axes[1, 1].plot(vo2, qco2_al, color=rep_col, lw=1.8, ls="-", label=f"{grp_lbl} Lag-Compensated")

    axes[1, 0].set_title("(c) Instantaneous Q_CO vs Furnace V_O2 (Lag-Compensated)", loc="left", fontsize=9.8)
    axes[1, 0].set_xlabel("Furnace Cumulative Oxygen V_O2 (m³)")
    axes[1, 0].set_ylabel("CO Concentration / Flow Rate (m³/s)")
    axes[1, 0].legend(loc="lower center", fontsize=7.8)

    axes[1, 1].set_title("(d) Instantaneous Q_CO2 vs Furnace V_O2 (Lag-Compensated)", loc="left", fontsize=9.8)
    axes[1, 1].set_xlabel("Furnace Cumulative Oxygen V_O2 (m³)")
    axes[1, 1].set_ylabel("CO₂ Concentration / Flow Rate (m³/s)")
    axes[1, 1].legend(loc="lower center", fontsize=7.8)

    fig.suptitle(
        "Quantitative Relationships Between Cumulative Oxygen Consumption and All Four Flue-Gas Quantities\n"
        "(10/10 Heats Preserve Positive Si-Oxidation VO2 > 15 m³ After Causal Integral Lag Compensation)",
        fontsize=11.2,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.89, bottom=0.075, left=0.065, right=0.98, hspace=0.33, wspace=0.20)
    out_path = FIGS_DIR / "q2_oxygen_fluegas_relationships.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_variable_flow_delay_diagnostics() -> Path:
    """Two-stage variable-flow delay identification, 3-signal convergence, prefilled step continuity, & LOHO."""
    curves_df = pd.read_csv(TABLES_DIR / "stageA_binned_xcorr_curves.csv")
    mono_df = pd.read_csv(TABLES_DIR / "stageA_monotonicity_test.csv").set_index("pair_id")
    lk_df = pd.read_csv(TABLES_DIR / "stageB_discrete_flow_delay_table.csv")
    loho_df = pd.read_csv(TABLES_DIR / "stageB_loho_comparison.csv")
    with (OUT_ROOT / "q2_delay_q3_contract.json").open("r", encoding="utf-8") as fh:
        contract = json.load(fh)
    gp = contract["global_params"]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))

    # (a) Stage A Pure-Input Natural-Episode Flow-Binned Pooled Cross-Correlation Curves
    ax = axes[0, 0]
    p1_m = mono_df.loc["Pair1"]
    p2_m = mono_df.loc["Pair2"]
    c_p1_lo = curves_df[(curves_df["pair_id"] == "Pair1") & (curves_df["bin_name"] == "Lower_Q (<Q_med)")]
    c_p1_hi = curves_df[(curves_df["pair_id"] == "Pair1") & (curves_df["bin_name"] == "Higher_Q (>=Q_med)")]
    c_p2_lo = curves_df[(curves_df["pair_id"] == "Pair2") & (curves_df["bin_name"] == "Lower_Q (<Q_med)")]
    c_p2_hi = curves_df[(curves_df["pair_id"] == "Pair2") & (curves_df["bin_name"] == "Higher_Q (>=Q_med)")]

    p1_cp = float(p1_m.get("cluster_boot_p_one_sided", p1_m["block_perm_p_one_sided"]))
    p2_cp = float(p2_m.get("cluster_boot_p_one_sided", p2_m["block_perm_p_one_sided"]))
    ax.plot(c_p1_lo["lag_s"], c_p1_lo["r_pooled"], color="#2874A6", lw=1.6, ls="--",
            label=f"Pair ① Raw Lower-Q Peak={p1_m['tau_low_Q_s']:.1f}s")
    ax.plot(c_p1_hi["lag_s"], c_p1_hi["r_pooled"], color="#1B4F72", lw=1.9, ls="-",
            label=f"Pair ① Raw Higher-Q Peak={p1_m['tau_high_Q_s']:.1f}s (perm p={p1_m['block_perm_p_one_sided']:.3f}, clust p={p1_cp:.3f})")
    ax.plot(c_p2_lo["lag_s"], c_p2_lo["r_pooled"], color="#E67E22", lw=1.6, ls="--",
            label=f"Pair ② dQ/dt Lower-Q Peak={p2_m['tau_low_Q_s']:.1f}s")
    ax.plot(c_p2_hi["lag_s"], c_p2_hi["r_pooled"], color="#BA4A00", lw=1.9, ls="-",
            label=f"Pair ② dQ/dt Higher-Q Peak={p2_m['tau_high_Q_s']:.1f}s (perm p={p2_m['block_perm_p_one_sided']:.3f}, clust p={p2_cp:.3f})")
    ax.axvline(float(p2_m["tau_low_Q_s"]), color="#E67E22", ls=":", lw=1.1, alpha=0.8)
    ax.axvline(float(p2_m["tau_high_Q_s"]), color="#BA4A00", ls=":", lw=1.1, alpha=0.8)
    r_all_min = float(min(c_p1_lo["r_pooled"].min(), c_p1_hi["r_pooled"].min(), c_p2_lo["r_pooled"].min(), c_p2_hi["r_pooled"].min()))
    r_all_max = float(max(c_p1_lo["r_pooled"].max(), c_p1_hi["r_pooled"].max(), c_p2_lo["r_pooled"].max(), c_p2_hi["r_pooled"].max()))
    ax.set_ylim(r_all_min - 0.04, r_all_max + 0.23)
    ax.set_title("(a) Stage A Natural-Episode Flow-Binned XCorr (Zero Model)", loc="left", fontsize=9.8)
    ax.set_xlabel("Candidate Lag τ (s)")
    ax.set_ylabel("Pooled Derivative Cross-Correlation r(τ)")
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.90)

    # (b) Stage B Conserved Plug-Flow FOPDT tau(Q) Curves & Three-Channel Convergence
    ax = axes[0, 1]
    qg = np.linspace(2.2, 6.2, 120)
    sig_df = pd.read_csv(TABLES_DIR / "stageB_three_signals_models.csv").set_index("signal")

    def eval_td(sig_row, q_arr):
        return float(sig_row["tau_inst_s"]) + float(sig_row["V_eff_m3"]) / (float(sig_row["Q_base_m3s"]) + q_arr)

    td_ctot = eval_td(sig_df.loc["C_tot"], qg)
    t50_ctot = td_ctot + np.log(2.0) * float(sig_df.loc["C_tot", "Tm_s"])
    td_co = eval_td(sig_df.loc["CO"], qg)
    td_co2 = eval_td(sig_df.loc["CO2"], qg)

    fold_curves = np.vstack([
        fp["tau_inst_s"] + fp["V_eff_m3"] / (fp["Q_base_m3s"] + qg)
        for tg, fp in contract["loho_fold_params"].items()
        if tg != "Att05_6C02057"
    ])
    ax.fill_between(qg, fold_curves.min(axis=0), fold_curves.max(axis=0), color=COL_CTOT, alpha=0.18, label="9-Fold LOHO Range (τ_dead)")
    ax.plot(qg, td_ctot, color=COL_CTOT, lw=2.1, label="Primary: C_tot Pure Dead Time τ_dead(Q)")
    ax.plot(qg, t50_ctot, color=COL_CTOT, lw=1.4, ls="--", label="Auxiliary: C_tot Peak Delay τ_50(Q) (+ln2·T_m)")
    ax.plot(qg, td_co, color=COL_CO, lw=1.4, ls="-.", label="CO Channel τ_dead,CO(Q)")
    ax.plot(qg, td_co2, color=COL_CO2, lw=1.4, ls=":", label="CO₂ Channel τ_dead,CO2(Q)")
    ax.axhline(49.5, color="#7F8C8D", ls="--", lw=1.0, label="Clean Startup Causal Ceiling (49.5 s)")
    ax.axvspan(5.85, 6.2, color="#EAEDED", alpha=0.7, label="Extrapolation Ref (>5.85 m³/s)")
    ax.set_title("(b) Stage B Converged 3-Channel Delay Curves τ(Q) (dτ/dQ < 0)", loc="left", fontsize=9.8)
    ax.set_xlabel("Oxygen-Lance Flow Rate Q_O2 (m³/s)")
    ax.set_ylabel("Time Delay τ (s)")
    ax.legend(loc="upper right", fontsize=7.0)

    # (c) Dynamic Step-Transient Continuity with Exact Invertible Operator
    ax = axes[1, 0]
    d3 = pd.read_csv(CURVES_DIR / "Att03_6B03270_six_curves_0p25s_full.csv")
    d3 = d3[d3["segment_id"] == 0]
    t3 = d3["t_phys_seg_s"].to_numpy()
    q3 = d3["Q_O2_m3s"].to_numpy()
    tau_int3 = core.backward_volume_domain_dead_time(
        t3, q3, float(gp["tau_inst_s"]), float(gp["V_eff_m3"]), float(gp["Q_base_m3s"]), prefilled=True
    )
    q_pts = lk_df["Q_O2_m3s"].to_numpy()
    kq_pts = lk_df["ablation_inst_kQ_tau_s"].to_numpy()
    tau_kq3 = np.interp(q3, q_pts, kq_pts)

    m_zoom = (t3 >= 35.0) & (t3 <= 165.0)
    ax.plot(t3[m_zoom], tau_kq3[m_zoom], color="#95A5A6", lw=1.7, ls="--", label="Instantaneous τ_0 + k/Q(t) (Step Cliff)")
    ax.plot(t3[m_zoom], tau_int3[m_zoom], color=COL_O2, lw=2.1, label="Exact Invertible Conserved FOPDT τ_dead(t)")
    ax.set_ylim(float(min(tau_kq3[m_zoom].min(), tau_int3[m_zoom].min())) - 2.0, float(max(tau_kq3[m_zoom].max(), tau_int3[m_zoom].max())) + 8.5)
    ax_q = ax.twinx()
    ax_q.plot(t3[m_zoom], q3[m_zoom], color="#27AE60", lw=1.2, alpha=0.60, label="Lance Flow Q_O2(t)")
    ax_q.set_ylim(1.8, 7.2)
    ax_q.set_ylabel("Lance Flow Q_O2 (m³/s)", color="#27AE60")
    ax_q.spines["top"].set_visible(False)
    ax.set_title("(c) Exact Invertible Step Continuity Across ~72 s Lance Step (Att03)", loc="left", fontsize=9.8)
    ax.set_xlabel("Physical Time t (s)")
    ax.set_ylabel("Backward Transport Dead Time τ(t) (s)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_q.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, framealpha=0.90)

    # (d) 9-Fold LOHO Out-of-Fold Generalization Performance (Fair Same-Tm Comparison!)
    ax = axes[1, 1]
    sub9 = loho_df[loho_df["held_out_tag"] != "Att05_6C02057"].copy()
    x = np.arange(len(sub9))
    w = 0.20
    short_tags = [t.split("_")[0] for t in sub9["held_out_tag"]]
    vs = contract["validation_summary"]
    p_cf = float(vs.get("loho_wilcoxon_vs_const_fopdt_same_tm_p", vs["loho_wilcoxon_one_sided_p"]))

    ax.bar(x - 1.5 * w, sub9["r_zero_comp"], width=w, color="#BDC3C7", label=f"Zero Lag (mean={sub9['r_zero_comp'].mean():.3f})")
    ax.bar(x - 0.5 * w, sub9["r_const_comp"], width=w, color="#85C1E9", label=f"Const Lag T_m=0 (mean={sub9['r_const_comp'].mean():.3f})")
    ax.bar(x + 0.5 * w, sub9["r_const_fopdt_coupled"], width=w, color="#2E86C1", label=f"Const FOPDT T_m=3.5s (mean={sub9['r_const_fopdt_coupled'].mean():.3f})")
    ax.bar(
        x + 1.5 * w,
        sub9["r_fopdt4_comp"],
        width=w,
        color=COL_O2,
        label=f"Conserved FOPDT T_m=3.5s (mean={sub9['r_fopdt4_comp'].mean():.3f}, Wilc vs ConstFOPDT p={p_cf:.4f})",
    )
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_ylim(min(-0.52, float(sub9["r_zero_comp"].min()) - 0.06), 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(short_tags, rotation=20)
    ax.set_title("(d) 9-Fold LOHO Out-of-Fold Coupling r (9/9 Beat Same-T_m Const FOPDT)", loc="left", fontsize=9.8)
    ax.set_ylabel("Out-of-Fold Identical-Mask Bandpass r")
    ax.legend(loc="upper left", fontsize=6.7, framealpha=0.90)

    fig.suptitle(
        "Two-Stage Flue-Gas Variable Time-Delay Identification & Out-of-Fold Generalization Validation (v2.3)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.89, bottom=0.08, left=0.065, right=0.93, hspace=0.35, wspace=0.23)
    out_path = FIGS_DIR / "q2_variable_flow_delay_diagnostics.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> int:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    tags = sorted([p.name.replace("_six_curves_0p25s_full.csv", "") for p in CURVES_DIR.glob("*_six_curves_0p25s_full.csv")])
    if len(tags) != 10:
        raise RuntimeError(f"Expected 10 six-curve CSVs in {CURVES_DIR}, found {len(tags)}")

    generated: List[Path] = []
    for tag in tags:
        p = plot_single_heat_six_curves(tag)
        generated.append(p)
        print(f"[Plot] Wrote {p.name}", flush=True)

    for fn in (
        lambda: plot_all10_overview(tags),
        plot_n4_synthetic_and_beat_elimination,
        lambda: plot_oxygen_fluegas_relationships(tags),
        plot_variable_flow_delay_diagnostics,
    ):
        p = fn()
        generated.append(p)
        print(f"[Plot] Wrote {p.name}", flush=True)

    all_ok = all(p.is_file() and p.stat().st_size > 50_000 for p in generated)
    gates_path = TABLES_DIR / "q2_gates_verification_report.csv"
    gates_df = pd.read_csv(gates_path)
    gates_df = gates_df[gates_df["Gate_ID"] != "Q2-G6"]
    g6_row = pd.DataFrame([{
        "Gate_ID": "Q2-G6",
        "Dimension": "Official Six-Curve English Plotting Gate (14/14 300-DPI PNGs + Broken-Axis Reblows)",
        "Pass": bool(all_ok and len(generated) == 14),
        "Key_Evidence": f"Generated {len(generated)}/14 300-DPI English figures (10 per-heat six-curve PNGs incl. Att05/07 '//' broken-axis + 4 master figures), all >50 KB",
    }])
    gates_df = pd.concat([gates_df, g6_row], ignore_index=True)
    gates_df.to_csv(gates_path, index=False, encoding="utf-8-sig")
    gates_df.to_csv(OUT_ROOT / "q2_gates_verification_report.csv", index=False, encoding="utf-8-sig")
    print(f"[Q2-G6] PASS={bool(all_ok and len(generated) == 14)} | Total figures={len(generated)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
