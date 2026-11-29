# -*- coding: utf-8 -*-
"""
Generate Stage-0 (Section 2) & Problem-1 Anatomy (Section 4.1) Vector PDF + High-DPI PNG Figures
strictly from audited git-tracked CSV/JSON tables in `results/`:
  1. fig_l0_01_traps_and_pava_clock.pdf (.png)       [6.75 x 3.62 in]
  2. fig_l0_02_nist_wavelength_and_grid.pdf (.png)   [6.75 x 3.56 in]
  3. fig_q1_00_anatomy_and_noise.pdf (.png)          [6.75 x 3.62 in]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.svg_pdf_engine import PAL, SVGAxes, _fmt_svg_sub, render_html_figure

L0_SUM = ROOT / "results" / "layer0" / "l0_all10_summary.csv"
L0_LOHO = ROOT / "results" / "layer0" / "l0_att05_10seed_loho.csv"
L0_TRIG = ROOT / "results" / "q2_v20" / "tables" / "l0_labelfree_trigger_and_drop_audit.csv"
O2_STEPS = ROOT / "results" / "verification" / "o2_step_reports.json"
Q1_NOISE = ROOT / "results" / "q1_anatomy" / "q1_noise_profile.csv"
Q1_ACC = ROOT / "results" / "q1_v22" / "q1_v22_all10_acceptance_table.csv"
Q1_FEAS = ROOT / "results" / "q1_v22" / "q1_v22_downstream_q3_feasibility.csv"

GRID_CSS = """
.grid-2x2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  grid-template-rows: auto auto;
  column-gap: 12px;
  row-gap: 7px;
  padding: 4px 6px 2px 6px;
  width: 100%;
  height: 100%;
}
.leg-item > span.lbl {
  display: inline;
}
"""


def build_fig_l0_01() -> None:
    df_l0 = pd.read_csv(L0_SUM)
    df_tr = pd.read_csv(L0_TRIG)
    df_cv = pd.read_csv(L0_LOHO)
    o2_rep = json.loads(O2_STEPS.read_text(encoding="utf-8"))

    xs = np.arange(1, 11, dtype=float)

    # --- Panel a: Label-Free Stoichiometric Trigger (Nominal eta_nom vs Audited K_gas) ---
    ax_a = SVGAxes(316, 130, (0.4, 10.6), (2.4, 7.1), margin=(34, 10, 24, 5))
    ax_a.hband(5.40, 6.60, PAL["teal"], opacity=0.11)
    ax_a.hband(3.20, 5.30, PAL["amber"], opacity=0.10)
    ax_a.draw_grid_and_axes(
        list(range(1, 11)),
        [3, 4, 5, 6, 7],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (A01–A04: 6B, A05–A10: 6C)",
        ylabel="O₂ ratio, K_gas",
    )
    ax_a.hline(4.05, PAL["crimson"], sw=1.0, dash="3.5,2.2")
    ax_a.hline(float(df_l0["O2_Balance_Ratio"].mean()), PAL["teal"], sw=0.85, dash="2,2")

    eta_nom = df_tr["Apparent_O2_Ratio_Nominal"].to_numpy(dtype=float)
    kgas_aud = df_l0["O2_Balance_Ratio"].to_numpy(dtype=float)
    for i in range(10):
        x = float(xs[i])
        y0, y1 = float(eta_nom[i]), float(kgas_aud[i])
        col = PAL["sapphire"] if df_l0.loc[i, "Group"] == "6B" else PAL["vermilion"]
        if df_tr.loc[i, "LabelFree_Auto_Route"] == "Global_PAVA_Slowness_Reconstruction":
            ax_a.els.append(
                f'<line x1="{ax_a.tx(x):.1f}" y1="{ax_a.ty(y0):.1f}" '
                f'x2="{ax_a.tx(x):.1f}" y2="{ax_a.ty(y1):.1f}" '
                f'stroke="{PAL["crimson"]}" stroke-width="1.25" stroke-dasharray="2.2,1.6"/>'
            )
            ax_a.scatter([x], [y0], PAL["crimson"], r=2.9, marker="diamond")
        ax_a.scatter([x], [y1], col, r=2.8)

    ax_a.els.append(
        f'<text x="{ax_a.tx(5.25):.1f}" y="{ax_a.ty(3.02):.1f}" font-size="6.7" font-weight="700" '
        f'fill="{PAL["crimson"]}">Att05 raw η=3.05 (&lt;4.05) → PAVA 5.68</text>'
    )
    ax_a.els.append(
        f'<text x="{ax_a.tx(10.45):.1f}" y="{ax_a.ty(6.73):.1f}" text-anchor="end" font-size="6.5" '
        f'fill="{PAL["teal"]}" font-weight="700">Audited band [5.46, 6.53] (mean 5.94)</text>'
    )
    ax_a.els.append(
        f'<text x="{ax_a.tx(0.6):.1f}" y="{ax_a.ty(4.25):.1f}" font-size="6.5" '
        f'fill="{PAL["crimson"]}">{_fmt_svg_sub("η_crit")} = 4.05</text>'
    )

    # --- Panel b: 20-Row Apparent O2 Burst vs Implicit Drop Rate Phase Plane ---
    ax_b = SVGAxes(316, 130, (-2.0, 53.0), (5.8, 15.6), margin=(34, 10, 24, 5))
    ax_b.hband(9.60, 15.6, PAL["vermilion"], opacity=0.09)
    ax_b.draw_grid_and_axes(
        [0, 10, 20, 30, 40, 50],
        [6, 8, 10, 12, 14],
        xlabel="Diagnostic packet-drop rate, Drop% (%)",
        ylabel="Max 20-row Q_O₂ (m³/s)",
    )
    ax_b.hline(9.60, PAL["crimson"], sw=1.0, dash="3.5,2.2")

    drops = df_tr["Implicit_Drop_Rate_Pct"].to_numpy(dtype=float)
    qburst = df_tr["Max_20Frame_Apparent_QO2_m3s"].to_numpy(dtype=float)
    for i in range(10):
        route = str(df_tr.loc[i, "LabelFree_Auto_Route"])
        if route == "Global_PAVA_Slowness_Reconstruction":
            col, mk = PAL["crimson"], "diamond"
        elif route == "Localized_Burst_PAVA_Repair":
            col, mk = PAL["vermilion"], "square"
        else:
            col, mk = PAL["sapphire"], "circle"
        ax_b.scatter([drops[i]], [qburst[i]], col, r=3.0, marker=mk)

    ax_b.els.append(
        f'<text x="{ax_b.tx(8.1):.1f}" y="{ax_b.ty(12.20):.1f}" font-size="6.7" font-weight="700" '
        f'fill="{PAL["vermilion"]}">Att06 (7.2%, 11.76 m³/s): 22 s stall</text>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(47.8):.1f}" y="{ax_b.ty(13.30):.1f}" text-anchor="end" font-size="6.7" '
        f'font-weight="700" fill="{PAL["crimson"]}">Att05 (48.7%, 14.38): global PAVA</text>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(9.6):.1f}" y="{ax_b.ty(8.35):.1f}" font-size="6.5" fill="{PAL["sapphire"]}">'
        f'Att02 (8.7%, ≤8.08): soft anchor</text>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(51.8):.1f}" y="{ax_b.ty(9.95):.1f}" text-anchor="end" font-size="6.4" '
        f'fill="{PAL["crimson"]}">{_fmt_svg_sub("Q_burst,crit")} = 9.60 m³/s (10/10 route)</text>'
    )

    # --- Panel c: 5-Fold LOHO PAVA Clock Validation Across 10 Seeds (50 Runs) ---
    ax_c = SVGAxes(316, 130, (0.4, 5.6), (0.0, 24.6), margin=(34, 10, 24, 5))
    ax_c.draw_grid_and_axes(
        [1, 2, 3, 4, 5],
        [0, 6, 12, 18, 24],
        xtick_labels=["Att06", "Att07", "Att08", "Att09", "Att10"],
        xlabel="Held-out clean 6C heat (10 random 47%-drop seeds each)",
        ylabel="Clock error (s)",
    )
    ax_c.hline(8.52, PAL["navy"], sw=1.0, dash="3.5,2")

    holdouts = ["Att06_6C02058", "Att07_6C02059", "Att08_6C02060", "Att09_6C02107", "Att10_6C02108"]
    for idx, htag in enumerate(holdouts, start=1):
        sub = df_cv[df_cv["Holdout_Heat"] == htag]
        rmses = sub["RMSE_s"].to_numpy(dtype=float)
        maxes = sub["MaxAbsErr_s"].to_numpy(dtype=float)
        m_rmse = float(rmses.mean())
        m_max = float(maxes.mean())
        ax_c.els.append(
            f'<line x1="{ax_c.tx(idx):.1f}" y1="{ax_c.ty(m_rmse):.1f}" '
            f'x2="{ax_c.tx(idx):.1f}" y2="{ax_c.ty(m_max):.1f}" '
            f'stroke="{PAL["muted"]}" stroke-width="1.2"/>'
        )
        jit = np.linspace(-0.12, 0.12, len(rmses))
        ax_c.scatter(idx + jit, rmses, PAL["sapphire"], r=1.9, opacity=0.65, sw=0.3)
        ax_c.scatter([idx], [m_rmse], PAL["vermilion"], r=3.1)
        ax_c.scatter([idx], [m_max], PAL["slate"], r=2.3, marker="square")
        ax_c.els.append(
            f'<text x="{ax_c.tx(idx):.1f}" y="{ax_c.ty(m_rmse) + 10.2:.1f}" text-anchor="middle" '
            f'font-size="6.5" font-weight="700" fill="{PAL["navy"]}">{m_rmse:.1f}s</text>'
        )

    # Centered strictly over Att07-Att08 (x=1.32..3.62, max<=12.3s) so Att06 (18.0s) and Att09 (20.1s) are 100% clear
    ax_c.els.append(
        f'<rect x="{ax_c.tx(1.32):.1f}" y="{ax_c.ty(24.1):.1f}" width="121" height="15" rx="2.5" '
        f'fill="{PAL["teal_soft"]}" stroke="{PAL["teal"]}" stroke-width="0.65"/>'
    )
    ax_c.els.append(
        f'<text x="{ax_c.tx(2.47):.1f}" y="{ax_c.ty(24.1) + 10.1:.1f}" text-anchor="middle" font-size="6.1" font-weight="700" '
        f'fill="{PAL["teal"]}">50/50 min Δt = 0.500 s · RMSE 8.52 s</text>'
    )

    # --- Panel d: Frozen Raman Register Lockups & Reblow Cliff Separation ---
    ax_d = SVGAxes(316, 130, (0.4, 10.6), (0.0, 106.0), margin=(34, 10, 24, 5))
    ax_d.draw_grid_and_axes(
        list(range(1, 11)),
        [0, 25, 50, 75, 100],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (reblow cliff cut rows marked ★)",
        ylabel="Frozen Raman rows",
    )
    fr_cnt = df_l0["Gas_Flatline_Frames"].to_numpy(dtype=float)
    fr_pct = df_l0["Gas_Flatline_Ratio%"].to_numpy(dtype=float)
    reb_rows = df_l0["Reblow_Rows"].to_numpy(dtype=int)

    for i in range(10):
        x = float(xs[i])
        cnt = float(fr_cnt[i])
        col = PAL["sapphire"] if df_l0.loc[i, "Group"] == "6B" else PAL["vermilion"]
        px0 = ax_d.tx(x - 0.28)
        px1 = ax_d.tx(x + 0.28)
        py_top = ax_d.ty(cnt)
        py_bot = ax_d.ty(0.0)
        if cnt > 0:
            ax_d.els.append(
                f'<rect x="{px0:.1f}" y="{py_top:.1f}" width="{px1 - px0:.1f}" height="{py_bot - py_top:.1f}" '
                f'fill="{col}" fill-opacity="0.82" rx="1.2"/>'
            )
            ax_d.els.append(
                f'<text x="{ax_d.tx(x):.1f}" y="{py_top - 2.6:.1f}" text-anchor="middle" '
                f'font-size="6.0" fill="#334155">{int(cnt)} ({fr_pct[i]:.1f}%)</text>'
            )
        if reb_rows[i] > 0:
            ax_d.els.append(
                f'<text x="{ax_d.tx(x):.1f}" y="{py_top - 10.5:.1f}" text-anchor="middle" '
                f'font-size="6.6" font-weight="700" fill="{PAL["crimson"]}">★+{reb_rows[i]}</text>'
            )

    max_step_a5 = float(o2_rep[4]["pos_step_quantiles_5_25_50_75_90_95_99_100"][-1])
    ax_d.els.append(
        f'<rect x="{ax_d.tx(0.55):.1f}" y="{ax_d.ty(103.5):.1f}" width="184" height="15.0" rx="2.5" '
        f'fill="#FFF1F2" stroke="{PAL["crimson"]}" stroke-width="0.65"/>'
    )
    ax_d.els.append(
        f'<text x="{ax_d.tx(0.68):.1f}" y="{ax_d.ty(103.5) + 10.2:.1f}" font-size="6.2" font-weight="700" '
        f'fill="{PAL["crimson"]}">★ Reblow cuts: A05 r751 (ΔV={max_step_a5:.1f}m³), A07 r1434 · 0/44 false</text>'
    )

    html = f"""
    <div class="grid-2x2">
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">a</span><span class="p-ttl">Label-free stoichiometry check (<i class="m">η</i><sub>nom</sub> → <i class="m">K</i><sub>gas</sub>)</span><span class="p-sub">10 heats</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['sapphire']}">●</span><span class="lbl">6B audited</span></span>
          <span class="leg-item"><span style="color:{PAL['vermilion']}">●</span><span class="lbl">6C audited</span></span>
          <span class="leg-item"><span style="color:{PAL['crimson']}">◆</span><span class="lbl">Raw decimated</span></span>
        </div>
        {ax_a.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">b</span><span class="p-ttl">20-row burst O₂ flow vs. packet-drop routing</span><span class="p-sub">Zero heat ID</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['sapphire']}">●</span><span class="lbl">Keep 0.5<i class="m">k</i> s (8 heats)</span></span>
          <span class="leg-item"><span style="color:{PAL['vermilion']}">■</span><span class="lbl">Stall repair</span></span>
          <span class="leg-item"><span style="color:{PAL['crimson']}">◆</span><span class="lbl">Global PAVA</span></span>
        </div>
        {ax_b.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">c</span><span class="p-ttl">5-fold LOHO PAVA clock (47% drops)</span><span class="p-sub">50 runs</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['vermilion']}">●</span><span class="lbl">Fold mean RMSE</span></span>
          <span class="leg-item"><span style="color:{PAL['sapphire']}">•</span><span class="lbl">Single-seed run</span></span>
          <span class="leg-item"><span style="color:{PAL['slate']}">■</span><span class="lbl">Mean max |<i class="m">t̂</i> − <i class="m">t</i>|</span></span>
        </div>
        {ax_c.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">d</span><span class="p-ttl">Frozen Raman register lockups &amp; reblow cuts</span><span class="p-sub">≤ 6.1%</span></div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-box" style="background:{PAL['sapphire']}"></span><span class="lbl">6B freeze rows</span></span>
          <span class="leg-item"><span class="sw-box" style="background:{PAL['vermilion']}"></span><span class="lbl">6C freeze rows</span></span>
          <span class="leg-item" style="color:{PAL['crimson']};font-weight:700"><span class="lbl">★ Post-turndown reblow</span></span>
        </div>
        {ax_d.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "fig_l0_01_traps_and_pava_clock", width_in=6.75, height_in=3.62, extra_css=GRID_CSS)


def build_fig_l0_02() -> None:
    df_l0 = pd.read_csv(L0_SUM)
    df_fe = pd.read_csv(Q1_FEAS)
    xs = np.arange(1, 11, dtype=float)

    # --- Panel a: 1-Parameter NIST Grating Shift b_h Across Converters 6B & 6C ---
    ax_a = SVGAxes(316, 128, (0.4, 10.6), (-0.18, 0.98), margin=(36, 10, 24, 5))
    ax_a.vband(0.4, 4.5, PAL["sapphire"], opacity=0.07)
    ax_a.vband(4.5, 10.6, PAL["vermilion"], opacity=0.06)
    ax_a.draw_grid_and_axes(
        list(range(1, 11)),
        [-0.1, 0.0, 0.25, 0.50, 0.75],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (bimodal grating offset)",
        ylabel="Shift b_h (nm)",
    )
    ax_a.hline(0.0, "#475569", sw=0.8, dash="2.5,2")
    bh = df_l0["WL_Shift_b_nm"].to_numpy(dtype=float)
    for i in range(10):
        x = float(xs[i])
        y = float(bh[i])
        col = PAL["sapphire"] if i < 4 else PAL["vermilion"]
        ax_a.els.append(
            f'<line x1="{ax_a.tx(x):.1f}" y1="{ax_a.ty(0.0):.1f}" '
            f'x2="{ax_a.tx(x):.1f}" y2="{ax_a.ty(y):.1f}" stroke="{col}" stroke-width="1.6"/>'
        )
        ax_a.scatter([x], [y], col, r=3.0)
        dy = -4.6 if y >= 0 else 9.5
        ax_a.els.append(
            f'<text x="{ax_a.tx(x):.1f}" y="{ax_a.ty(y) + dy:.1f}" text-anchor="middle" '
            f'font-size="6.1" font-weight="700" fill="{col}">{y:+.2f}</text>'
        )
    ax_a.els.append(
        f'<text x="{ax_a.tx(2.5):.1f}" y="{ax_a.ty(0.92):.1f}" text-anchor="middle" font-size="6.6" '
        f'font-weight="700" fill="{PAL["sapphire"]}">Converter 6B (+0.61 to +0.75 nm)</text>'
    )
    ax_a.els.append(
        f'<text x="{ax_a.tx(7.5):.1f}" y="{ax_a.ty(0.92):.1f}" text-anchor="middle" font-size="6.6" '
        f'font-weight="700" fill="{PAL["vermilion"]}">Converter 6C (−0.05 to +0.03 nm)</text>'
    )

    # --- Panel b: Composite 3-Line Bias vs Worst Single-Line Residual ---
    ax_b = SVGAxes(316, 128, (0.4, 10.6), (0.0, 0.23), margin=(36, 10, 24, 5))
    ax_b.hband(0.0, 0.20, PAL["teal"], opacity=0.09)
    ax_b.draw_grid_and_axes(
        list(range(1, 11)),
        [0.0, 0.05, 0.10, 0.15, 0.20],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (NIST Na 589.29, K 766.49 / 769.90 nm)",
        ylabel="Residual (nm)",
    )
    ax_b.hline(0.20, PAL["crimson"], sw=0.95, dash="3.5,2.2")
    bias3 = df_l0["ThreeLine_Bias_nm"].to_numpy(dtype=float)
    max3 = df_l0["All3_MaxErr_nm"].to_numpy(dtype=float)
    for i in range(10):
        x = float(xs[i])
        ax_b.els.append(
            f'<line x1="{ax_b.tx(x):.1f}" y1="{ax_b.ty(bias3[i]):.1f}" '
            f'x2="{ax_b.tx(x):.1f}" y2="{ax_b.ty(max3[i]):.1f}" stroke="{PAL["muted"]}" stroke-width="1.2"/>'
        )
    ax_b.scatter(xs, max3, PAL["amber"], r=2.9, marker="square")
    ax_b.scatter(xs, bias3, PAL["teal"], r=2.9)
    ax_b.els.append(
        f'<text x="{ax_b.tx(10.45):.1f}" y="{ax_b.ty(0.207):.1f}" text-anchor="end" font-size="6.4" '
        f'font-weight="700" fill="{PAL["crimson"]}">0.20 nm gate (2-param UV warp = 0.551 nm)</text>'
    )
    # Placed in clear upper-left whitespace above A01-A05 max bars (<= 0.1255 nm)
    ax_b.els.append(
        f'<text x="{ax_b.tx(0.55):.1f}" y="{ax_b.ty(0.168):.1f}" font-size="6.4" font-weight="700" '
        f'fill="{PAL["teal"]}">Max 3-line |bias| = 0.0252 nm</text>'
    )

    # --- Panel c: Strictly Interior Common Grid Margin Audit (Left Col-3 & Right Col-2046) ---
    ax_c = SVGAxes(316, 128, (0.4, 10.6), (0.0, 6.8), margin=(36, 10, 24, 5))
    ax_c.draw_grid_and_axes(
        list(range(1, 11)),
        [0, 2, 4, 6],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (safety clearance outside Λ_com)",
        ylabel="Edge margin (nm)",
    )
    uv_clear = 343.0 - df_l0["WL_Cal_Col3_nm"].to_numpy(dtype=float)
    nir_clear = df_l0["WL_Cal_End_nm"].to_numpy(dtype=float) - 1022.5
    ax_c.polyline(xs, uv_clear, PAL["sapphire"], sw=1.35)
    ax_c.scatter(xs, uv_clear, PAL["sapphire"], r=2.7)
    ax_c.polyline(xs, nir_clear, PAL["vermilion"], sw=1.35, dash="3.5,2")
    ax_c.scatter(xs, nir_clear, PAL["vermilion"], r=2.7, marker="diamond")
    ax_c.els.append(
        f'<rect x="{ax_c.tx(4.65):.1f}" y="{ax_c.ty(6.35):.1f}" width="166" height="15.5" rx="2.5" '
        f'fill="{PAL["bg_card"]}" stroke="{PAL["slate"]}" stroke-width="0.6"/>'
    )
    ax_c.els.append(
        f'<text x="{ax_c.tx(4.80):.1f}" y="{ax_c.ty(6.35) + 10.4:.1f}" font-size="6.4" font-weight="700" '
        f'fill="{PAL["navy"]}">Min UV gap 0.582 nm · Min NIR gap 0.752 nm</text>'
    )

    # --- Panel d: Common-Grid Na & K1 Discrete Peak Lock (Before vs After b_h) ---
    ax_d = SVGAxes(316, 128, (0.4, 10.6), (-1.18, 1.06), margin=(36, 10, 24, 5))
    ax_d.hband(-0.52, 0.52, PAL["teal"], opacity=0.10)
    ax_d.draw_grid_and_axes(
        list(range(1, 11)),
        [-1.0, -0.5, 0.0, 0.5, 1.0],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (grid peak minus NIST reference)",
        ylabel="Grid Δλ (nm)",
    )
    ax_d.hline(0.0, "#64748B", sw=0.75, dash="2,2")
    na_cal = df_fe["Na_Peak_nm"].to_numpy(dtype=float) - 589.294
    k1_cal = df_fe["K_Peak_nm"].to_numpy(dtype=float) - 766.490
    na_raw = na_cal - bh
    for i in range(10):
        x = float(xs[i])
        if abs(bh[i]) > 0.2:
            ax_d.els.append(
                f'<line x1="{ax_d.tx(x - 0.10):.1f}" y1="{ax_d.ty(na_raw[i]):.1f}" '
                f'x2="{ax_d.tx(x - 0.10):.1f}" y2="{ax_d.ty(na_cal[i]):.1f}" '
                f'stroke="{PAL["light_slate"]}" stroke-width="1.2" stroke-dasharray="2,1.5"/>'
            )
    ax_d.scatter(xs - 0.10, na_raw, PAL["crimson"], r=2.4, marker="diamond", opacity=0.80)
    ax_d.scatter(xs - 0.10, na_cal, PAL["sapphire"], r=2.7)
    ax_d.scatter(xs + 0.14, k1_cal, PAL["teal"], r=2.5, marker="square")
    ax_d.els.append(
        f'<rect x="{ax_d.tx(3.55):.1f}" y="{ax_d.ty(1.01):.1f}" width="174" height="14.5" rx="2.5" '
        f'fill="{PAL["teal_soft"]}" stroke="{PAL["teal"]}" stroke-width="0.65"/>'
    )
    ax_d.els.append(
        f'<text x="{ax_d.tx(7.05):.1f}" y="{ax_d.ty(1.01) + 9.8:.1f}" text-anchor="middle" font-size="6.1" font-weight="700" '
        f'fill="{PAL["teal"]}">10/10 Na∈[589.0,589.5], K₁∈[766.5,767.0] nm</text>'
    )
    ax_d.els.append(
        f'<text x="{ax_d.tx(4.65):.1f}" y="{ax_d.ty(-0.96):.1f}" font-size="6.1" font-weight="700" '
        f'fill="{PAL["crimson"]}">← Raw 6B Na off by −0.55 to −1.04 nm</text>'
    )

    html = f"""
    <div class="grid-2x2">
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">a</span><span class="p-ttl">1-parameter NIST grating shift <i class="m">b<sub>h</sub></i></span><span class="p-sub">6B vs. 6C</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['sapphire']}">●</span><span class="lbl">Converter 6B (4 heats)</span></span>
          <span class="leg-item"><span style="color:{PAL['vermilion']}">●</span><span class="lbl">Converter 6C (6 heats)</span></span>
        </div>
        {ax_a.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">b</span><span class="p-ttl">Minimax–mean 3-line bias &amp; max residual</span><span class="p-sub">≤ 0.181 nm</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['teal']}">●</span><span class="lbl">Composite 3-line |bias|</span></span>
          <span class="leg-item"><span style="color:{PAL['amber']}">■</span><span class="lbl">Max single-line error</span></span>
        </div>
        {ax_b.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">c</span><span class="p-ttl">Interior 1360-ch grid <i class="m">Λ</i><sub>com</sub> clearance</span><span class="p-sub">343–1022.5 nm</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['sapphire']}">●</span><span class="lbl">UV margin above col 3</span></span>
          <span class="leg-item"><span style="color:{PAL['vermilion']}">◆</span><span class="lbl">NIR margin below col 2046</span></span>
        </div>
        {ax_c.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">d</span><span class="p-ttl">Common-grid Na &amp; K₁ peak lock</span><span class="p-sub">Δλ = 0.5 nm</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['crimson']}">◆</span><span class="lbl">Raw Na</span></span>
          <span class="leg-item"><span style="color:{PAL['sapphire']}">●</span><span class="lbl">Calibrated Na</span></span>
          <span class="leg-item"><span style="color:{PAL['teal']}">■</span><span class="lbl">Calibrated K₁</span></span>
        </div>
        {ax_d.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "fig_l0_02_nist_wavelength_and_grid", width_in=6.75, height_in=3.56, extra_css=GRID_CSS)


def build_fig_q1_00() -> None:
    df_ns = pd.read_csv(Q1_NOISE)
    df_ac = pd.read_csv(Q1_ACC)
    xs = np.arange(1, 11, dtype=float)

    # --- Panel a: 5-Fold Heteroscedastic Shot-Noise Growth Across Spectral Bands ---
    ax_a = SVGAxes(316, 130, (0.4, 10.6), (20.0, 192.0), margin=(36, 10, 24, 5))
    ax_a.draw_grid_and_axes(
        list(range(1, 11)),
        [30, 70, 110, 150, 185],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (5× UV-to-NIR shot-noise jump)",
        ylabel="Noise σ (ADC cts)",
    )
    s_uv = df_ns["dark_350_410_sigma"].to_numpy(dtype=float)
    s_mid = df_ns["mid_650_700_sigma"].to_numpy(dtype=float)
    s_nir = df_ns["high_800_850_sigma"].to_numpy(dtype=float)

    ax_a.polyline(xs, s_uv, PAL["sapphire"], sw=1.35)
    ax_a.scatter(xs, s_uv, PAL["sapphire"], r=2.5)
    ax_a.polyline(xs, s_mid, PAL["amber"], sw=1.35, dash="3.5,2")
    ax_a.scatter(xs, s_mid, PAL["amber"], r=2.5, marker="square")
    ax_a.polyline(xs, s_nir, PAL["vermilion"], sw=1.4)
    ax_a.scatter(xs, s_nir, PAL["vermilion"], r=2.7, marker="diamond")
    ax_a.els.append(
        f'<text x="{ax_a.tx(0.6):.1f}" y="{ax_a.ty(177):.1f}" font-size="6.4" font-weight="700" '
        f'fill="{PAL["vermilion"]}">800–850 nm: 84–179 cts vs. UV 35–38 cts</text>'
    )

    # --- Panel b: Surge-Adaptive Blackout Threshold Law alpha_h(q_surge) ---
    ax_b = SVGAxes(316, 130, (0.20, 1.62), (0.14, 0.42), margin=(36, 10, 24, 5))
    ax_b.draw_grid_and_axes(
        [0.3, 0.6, 0.9, 1.2, 1.5],
        [0.18, 0.25, 0.32, 0.38],
        xlabel="Upward surge dispersion, q_surge,h",
        ylabel="Cutoff α_h",
    )
    q_grid = np.linspace(0.20, 1.62, 120)
    a_grid = np.clip(0.46 - 0.19 * q_grid, 0.18, 0.38)
    ax_b.polyline(q_grid, a_grid, PAL["navy"], sw=1.35, dash="3.5,2")

    q_obs = df_ac["IQR_Up_Pri"].to_numpy(dtype=float)
    a_obs = df_ac["Alpha_h_Pri"].to_numpy(dtype=float)
    for i in range(10):
        col = PAL["sapphire"] if i < 4 else PAL["vermilion"]
        mk = "diamond" if i == 5 else "circle"
        ax_b.scatter([q_obs[i]], [a_obs[i]], col, r=3.1 if i == 5 else 2.7, marker=mk)

    ax_b.els.append(
        f'<text x="{ax_b.tx(0.25):.1f}" y="{ax_b.ty(0.195):.1f}" font-size="6.4" '
        f'font-weight="700" fill="{PAL["crimson"]}">Surging Att06 (q=1.50, {_fmt_svg_sub("α_h")}=0.18 · 79.6% kept)</text>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(0.62):.1f}" y="{ax_b.ty(0.395):.1f}" font-size="6.4" font-weight="700" '
        f'fill="{PAL["sapphire"]}">Calm heats ({_fmt_svg_sub("α_h")} = 0.36–0.38)</text>'
    )

    # --- Panel c: Two-Regime 65,535 Saturation Separation & Cosmic Spike Census ---
    ax_c = SVGAxes(316, 130, (0.4, 10.6), (0.0, 1180.0), margin=(38, 10, 24, 5))
    ax_c.draw_grid_and_axes(
        list(range(1, 11)),
        [0, 250, 500, 750, 1000],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (preserved crests vs. excised spikes)",
        ylabel="Pixel count",
    )
    sat_pts = df_ac["NarrowSat_Pts"].to_numpy(dtype=float)
    spk_pts = df_ac["Spike_Pts"].to_numpy(dtype=float)
    fl_fr = df_ac["Flash_Frames"].to_numpy(dtype=int)

    for i in range(10):
        x = float(xs[i])
        px_l0, px_l1 = ax_c.tx(x - 0.30), ax_c.tx(x - 0.02)
        py_s = ax_c.ty(sat_pts[i])
        py_0 = ax_c.ty(0.0)
        if sat_pts[i] > 0:
            ax_c.els.append(
                f'<rect x="{px_l0:.1f}" y="{py_s:.1f}" width="{px_l1 - px_l0:.1f}" height="{py_0 - py_s:.1f}" '
                f'fill="{PAL["teal"]}" rx="1.0"/>'
            )
        px_r0, px_r1 = ax_c.tx(x + 0.02), ax_c.tx(x + 0.30)
        py_k = ax_c.ty(spk_pts[i])
        if spk_pts[i] > 0:
            ax_c.els.append(
                f'<rect x="{px_r0:.1f}" y="{py_k:.1f}" width="{px_r1 - px_r0:.1f}" height="{py_0 - py_k:.1f}" '
                f'fill="{PAL["amber"]}" rx="1.0"/>'
            )
        if sat_pts[i] >= 200:
            ax_c.els.append(
                f'<text x="{ax_c.tx(x - 0.14):.1f}" y="{py_s - 2.6:.1f}" text-anchor="middle" '
                f'font-size="6.1" font-weight="700" fill="{PAL["teal"]}">{int(sat_pts[i])}</text>'
            )
        if fl_fr[i] > 0:
            top_y = min(py_s, py_k) - (10.5 if sat_pts[i] >= 200 else 3.0)
            ax_c.els.append(
                f'<text x="{ax_c.tx(x):.1f}" y="{max(top_y, 7.5):.1f}" text-anchor="middle" '
                f'font-size="6.0" font-weight="700" fill="{PAL["crimson"]}">⚡{fl_fr[i]}</text>'
            )

    # --- Panel d: 10-Heat Unwhitened vs Whitened Gavish-Donoho Rank Collapse ---
    ax_d = SVGAxes(316, 130, (0.4, 10.6), (0.0, 144.0), margin=(36, 10, 24, 5))
    ax_d.hband(12.0, 20.0, PAL["teal"], opacity=0.14)
    ax_d.draw_grid_and_axes(
        list(range(1, 11)),
        [0, 20, 50, 90, 125],
        xtick_labels=[f"A{i:02d}" for i in range(1, 11)],
        xlabel="Converter heat (80%–87% full-rate drop; A05: 50%)",
        ylabel="Subspace rank, K",
    )
    k_unw = df_ac["K_Unwhite_GD"].to_numpy(dtype=float)
    k_sel = df_ac["K_Selected"].to_numpy(dtype=float)
    for i in range(10):
        x = float(xs[i])
        ax_d.els.append(
            f'<line x1="{ax_d.tx(x):.1f}" y1="{ax_d.ty(k_unw[i]):.1f}" '
            f'x2="{ax_d.tx(x):.1f}" y2="{ax_d.ty(k_sel[i]):.1f}" '
            f'stroke="{PAL["light_slate"]}" stroke-width="1.5"/>'
        )
    ax_d.scatter(xs, k_unw, PAL["crimson"], r=2.7, marker="diamond")
    ax_d.scatter(xs, k_sel, PAL["teal"], r=2.9)
    ax_d.els.append(
        f'<text x="{ax_d.tx(2.6):.1f}" y="{ax_d.ty(133.5):.1f}" text-anchor="middle" font-size="6.4" '
        f'font-weight="700" fill="{PAL["crimson"]}">Unwhitened K = 30–124 (Att06=124)</text>'
    )
    ax_d.els.append(
        f'<text x="{ax_d.tx(10.45):.1f}" y="{ax_d.ty(27.0):.1f}" text-anchor="end" font-size="6.4" '
        f'font-weight="700" fill="{PAL["teal"]}">Whitened K ∈ [12, 19]</text>'
    )

    html = f"""
    <div class="grid-2x2">
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">a</span><span class="p-ttl">5-fold shot-noise growth across bands</span><span class="p-sub">UV to NIR</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['sapphire']}">●</span><span class="lbl">Dark UV (350–410)</span></span>
          <span class="leg-item"><span style="color:{PAL['amber']}">■</span><span class="lbl">Red (650–700)</span></span>
          <span class="leg-item"><span style="color:{PAL['vermilion']}">◆</span><span class="lbl">NIR (800–850 nm)</span></span>
        </div>
        {ax_a.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">b</span><span class="p-ttl">Surge-adaptive blackout cutoff <i class="m">α<sub>h</sub></i></span><span class="p-sub">Clip law</span></div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-dash" style="color:{PAL['navy']}"></span><span class="lbl">Clip law</span></span>
          <span class="leg-item"><span style="color:{PAL['sapphire']}">●</span><span class="lbl">6B heats</span></span>
          <span class="leg-item"><span style="color:{PAL['vermilion']}">●</span><span class="lbl">6C heats</span></span>
        </div>
        {ax_b.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">c</span><span class="p-ttl">Two-regime 65,535 saturation &amp; spike census</span><span class="p-sub">10 heats</span></div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-box" style="background:{PAL['teal']}"></span><span class="lbl">Kept Na/K (&gt;65535)</span></span>
          <span class="leg-item"><span class="sw-box" style="background:{PAL['amber']}"></span><span class="lbl">Spikes</span></span>
          <span class="leg-item" style="color:{PAL['crimson']};font-weight:700"><span class="lbl">⚡ Spark flashes (frames)</span></span>
        </div>
        {ax_c.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">d</span><span class="p-ttl">10-heat Gavish–Donoho rank collapse</span><span class="p-sub">50%–87% drop</span></div>
        <div class="leg-row">
          <span class="leg-item"><span style="color:{PAL['crimson']}">◆</span><span class="lbl">Unwhitened <i class="m">K</i><sub>unw</sub></span></span>
          <span class="leg-item"><span style="color:{PAL['teal']}">●</span><span class="lbl">Whitened <i class="m">K</i> ∈ [12, 19]</span></span>
        </div>
        {ax_d.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "fig_q1_00_anatomy_and_noise", width_in=6.75, height_in=3.62, extra_css=GRID_CSS)


if __name__ == "__main__":
    build_fig_l0_01()
    build_fig_l0_02()
    build_fig_q1_00()
