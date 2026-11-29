# -*- coding: utf-8 -*-
"""
Generate Problem 2 Infinite-Resolution Vector PDF + High-DPI PNG Figures via `svg_pdf_engine`:
  1. q2_n4_synthetic_and_beat_elimination.pdf (.png)  [6.75 x 3.55 in]
  2. q2_all10_six_curves_overview.pdf (.png)          [3.32 x 3.85 in]
  3. Att05_6C02057_six_curves_official.pdf (.png)     [3.32 x 3.85 in]
  4. q2_variable_flow_delay_diagnostics.pdf (.png)    [6.75 x 3.65 in]
  5. q2_oxygen_fluegas_relationships.pdf (.png)       [6.75 x 3.55 in]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.q2 import q2_core_v20 as core
from src.viz.svg_pdf_engine import PAL, SVGAxes, render_html_figure

Q2_DIR = ROOT / "results" / "q2_v20"
SIX_DIR = Q2_DIR / "six_curves"
TAB_DIR = Q2_DIR / "tables"

TAGS_10 = [
    ("Att01_6B03205", "6B", "Att01"),
    ("Att02_6B03206", "6B", "Att02"),
    ("Att03_6B03270", "6B", "Att03"),
    ("Att04_6B03271", "6B", "Att04"),
    ("Att05_6C02057", "6C", "Att05"),
    ("Att06_6C02058", "6C", "Att06"),
    ("Att07_6C02059", "6C", "Att07"),
    ("Att08_6C02060", "6C", "Att08"),
    ("Att09_6C02107", "6C", "Att09"),
    ("Att10_6C02108", "6C", "Att10"),
]


def _extract_grey_spikes(img_rgb: np.ndarray, x0: int, x1: int, y0: int, y1: int, xlim: tuple[float, float], ylim: tuple[float, float]):
    """Extract exact vertical min/max grey finite-difference spike comb from lossless Q2 PNG."""
    sub = img_rgb[y0:y1 + 1, x0:x1 + 1]
    r, g, b = sub[:, :, 0].astype(int), sub[:, :, 1].astype(int), sub[:, :, 2].astype(int)
    # Grey spike line pixels: low saturation, brightness between 165 and 228 (excluding grid ~236+)
    grey = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) <= 12) & (r >= 165) & (r <= 226)
    # Mask top legend area (top 26% height, right 60% width)
    h, w = r.shape
    grey[:int(0.27 * h), int(0.35 * w):] = False
    segs = []
    # Sample every 2 pixels horizontally
    for cx in range(0, w, 2):
        ys = np.where(grey[:, cx])[0]
        if len(ys) >= 2:
            tx = xlim[0] + (cx / max(w - 1, 1)) * (xlim[1] - xlim[0])
            y_hi = ylim[0] + (1.0 - float(ys.min()) / max(h - 1, 1)) * (ylim[1] - ylim[0])
            y_lo = ylim[0] + (1.0 - float(ys.max()) / max(h - 1, 1)) * (ylim[1] - ylim[0])
            segs.append((tx, max(0.0, y_lo), y_hi))
    return segs


def build_q2_fig1_mpn_beat() -> None:
    df_syn = pd.read_csv(TAB_DIR / "n4_synthetic_series.csv")
    df_par = pd.read_csv(TAB_DIR / "n4_synthetic_pareto_selection.csv")
    df_par = df_par[df_par["lam"] > 0].sort_values("lam")

    df_a1 = pd.read_csv(SIX_DIR / "Att01_6B03205_six_curves_0p25s_full.csv")
    df_a6 = pd.read_csv(SIX_DIR / "Att06_6C02058_six_curves_0p25s_full.csv")

    ref_im = np.array(Image.open(Q2_DIR / "figures" / "q2_n4_synthetic_and_beat_elimination.png").convert("RGB"))
    # Verified axis boxes in 3780x2340 PNG:
    # Panel c (BL): x=[250..1712], y=[1345..2153], xlim=[-36, 776], ylim=[-0.55, 11.95]
    # Panel d (BR): x=[2057..3518], y=[1345..2153], xlim=[-34, 722], ylim=[-0.55, 11.45]
    sp_c = _extract_grey_spikes(ref_im, 251, 1711, 1346, 2152, (-36.0, 776.0), (-0.55, 11.95))
    sp_d = _extract_grey_spikes(ref_im, 2058, 3517, 1346, 2152, (-34.0, 722.0), (-0.55, 11.45))

    # --- Panel a: Synthetic PLC benchmark + zoomed step inset ---
    ax_a = SVGAxes(312, 132, (0, 715), (0, 12.2), margin=(32, 8, 23, 4))
    ca = ax_a.add_clip("ca_q2")
    ax_a.draw_grid_and_axes([0, 150, 300, 450, 600, 700], [0, 4, 8, 12], xlabel="Time, t (s)", ylabel="O₂ flow (m³/s)")
    ax_a.polyline(df_syn["t_s"].iloc[::2], df_syn["q_naive_m3s"].iloc[::2], "#CBD5E1", sw=0.75, clip_id=ca)
    ax_a.polyline(df_syn["t_s"].iloc[::3], df_syn["q_true_m3s"].iloc[::3], "#0F172A", sw=1.25, dash="3.5,2", clip_id=ca)
    ax_a.polyline(df_syn["t_s"].iloc[::3], df_syn["q_tv_selected_m3s"].iloc[::3], PAL["vermilion"], sw=1.35, clip_id=ca)
    ax_a.els.append(
        f'<rect x="{ax_a.tx(125):.1f}" y="{ax_a.ty(11.7):.1f}" width="136" height="16" rx="2.5" '
        f'fill="#FFF7ED" stroke="{PAL["vermilion"]}" stroke-width="0.65"/>'
    )
    ax_a.els.append(
        f'<text x="{ax_a.tx(125) + 68:.1f}" y="{ax_a.ty(11.7) + 11.0:.1f}" text-anchor="middle" '
        f'font-size="6.9" font-weight="700" fill="#9A3412">RMSE: 0.973 → 0.074 m³/s (0 spikes)</text>'
    )

    # --- Panel b: Constrained Pareto selection of lambda* = 0.025 ---
    ax_b = SVGAxes(312, 132, (2.5e-4, 0.24), (0.0, 0.56), margin=(34, 30, 23, 4), xscale="log")
    cb = ax_b.add_clip("cb_q2")
    ax_b.vband(0.001, 0.028, PAL["teal"], 0.10, cb)
    ax_b.draw_grid_and_axes(
        [1e-3, 1e-2, 1e-1],
        [0.0, 0.15, 0.30, 0.45],
        xtick_labels=["10⁻³", "10⁻²", "10⁻¹"],
        xlabel="Normalized Pseudo-Huber TV weight, λ̃ (log scale)",
        ylabel="Flow RMSE (m³/s)",
    )
    # Right axis for steady beat spikes (0..88 mapped onto 0..0.56)
    sp_tot = (df_par["spikes_mid150_500"] + df_par["spikes_late565_685"]).to_numpy()
    sp_scaled = sp_tot / 88.0 * 0.54
    xr = ax_b.ml + ax_b.pw
    ax_b.els.append(f'<line x1="{xr:.1f}" y1="{ax_b.mt:.1f}" x2="{xr:.1f}" y2="{ax_b.mt + ax_b.ph:.1f}" stroke="{PAL["amber"]}" stroke-width="0.8"/>')
    for sv in [0, 40, 80]:
        py_s = ax_b.ty(sv / 88.0 * 0.54)
        ax_b.els.append(f'<line x1="{xr:.1f}" y1="{py_s:.1f}" x2="{xr + 3:.1f}" y2="{py_s:.1f}" stroke="{PAL["amber"]}" stroke-width="0.75"/>')
        ax_b.els.append(f'<text x="{xr + 4.8:.1f}" y="{py_s + 2.6:.1f}" font-size="7.5" fill="#B45309">{sv}</text>')
    cy_b = ax_b.mt + ax_b.ph / 2
    ax_b.els.append(
        f'<text x="{ax_b.w - 3.5:.1f}" y="{cy_b:.1f}" text-anchor="middle" font-size="8.0" fill="#B45309" '
        f'transform="rotate(-90 {ax_b.w - 3.5:.1f} {cy_b:.1f})">Beat spikes</text>'
    )
    ax_b.polyline(df_par["lam"], sp_scaled, PAL["amber"], sw=1.2, dash="3,2", clip_id=cb)
    ax_b.scatter(df_par["lam"], sp_scaled, PAL["amber"], r=2.3, marker="square")
    ax_b.polyline(df_par["lam"], df_par["rmse_vs_q_true_m3s"], PAL["sapphire"], sw=1.45, clip_id=cb)
    ax_b.scatter(df_par["lam"], df_par["rmse_vs_q_true_m3s"], PAL["sapphire"], r=2.5)
    ax_b.vline(0.025, PAL["teal"], sw=1.15, dash="3.5,2")
    ax_b.scatter([0.025], [0.07378], PAL["vermilion"], r=3.5)
    ax_b.els.append(
        f'<text x="{ax_b.tx(0.025) - 4:.1f}" y="{ax_b.ty(0.39):.1f}" text-anchor="end" font-size="7.4" font-weight="700" fill="#065F46">'
        f'Selected λ̃* = 0.025 →</text>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(0.0042):.1f}" y="{ax_b.ty(0.49):.1f}" text-anchor="middle" font-size="6.8" fill="#065F46">'
        f'Feasible 0-beat zone</text>'
    )

    # --- Panel c: Real Heat Att01 (6B03205) ---
    ax_c = SVGAxes(312, 130, (0, 745), (0, 11.8), margin=(32, 8, 23, 4))
    cc = ax_c.add_clip("cc_q2")
    ax_c.draw_grid_and_axes([0, 150, 300, 450, 600, 740], [0, 4, 8, 11], xlabel="Physical time, t_phys (s)", ylabel="O₂ flow (m³/s)")
    # Render vertical grey raw finite-diff spike comb cleanly
    comb_c = [
        f"M {ax_c.tx(tx):.1f} {ax_c.ty(ylo):.1f} L {ax_c.tx(tx):.1f} {ax_c.ty(yhi):.1f}"
        for tx, ylo, yhi in sp_c if 0.0 <= tx <= 740.0
    ]
    ax_c.els.append(f'<path d="{" ".join(comb_c)}" stroke="#CBD5E1" stroke-width="0.75" clip-path="url(#{cc})"/>')
    d1 = df_a1[df_a1["segment_id"] == 0].iloc[::4]
    ax_c.polyline(d1["t_phys_seg_s"], d1["Q_O2_m3s"], PAL["vermilion"], sw=1.40, clip_id=cc, halo=True)
    ax_c.els.append(
        f'<text x="{ax_c.tx(370):.1f}" y="{ax_c.ty(10.8):.1f}" text-anchor="middle" font-size="7.1" font-weight="700" fill="#9A3412">'
        f'0 mid-blow beat spikes (vs. 67 raw) · KKT = 2.43×10⁻⁹</text>'
    )

    # --- Panel d: Real Heat Att06 (6C02058) freeze-burst stability ---
    ax_d = SVGAxes(312, 130, (0, 695), (0, 11.5), margin=(32, 8, 23, 4))
    cd = ax_d.add_clip("cd_q2")
    ax_d.vband(78.0, 115.0, PAL["amber"], 0.20, cd)
    ax_d.draw_grid_and_axes([0, 150, 300, 450, 600, 690], [0, 4, 8, 11], xlabel="Physical time, t_phys (s)", ylabel="O₂ flow (m³/s)")
    comb_d = [
        f"M {ax_d.tx(tx):.1f} {ax_d.ty(ylo):.1f} L {ax_d.tx(tx):.1f} {ax_d.ty(yhi):.1f}"
        for tx, ylo, yhi in sp_d if 0.0 <= tx <= 688.0
    ]
    ax_d.els.append(f'<path d="{" ".join(comb_d)}" stroke="#CBD5E1" stroke-width="0.75" clip-path="url(#{cd})"/>')
    d6 = df_a6[df_a6["segment_id"] == 0].iloc[::4]
    ax_d.polyline(d6["t_phys_seg_s"], d6["Q_O2_m3s"], PAL["plum"], sw=1.40, clip_id=cd, halo=True)
    ax_d.els.append(
        f'<text x="{ax_d.tx(120):.1f}" y="{ax_d.ty(10.5):.1f}" font-size="7.0" font-weight="700" fill="#9A3412">'
        f'← 22 s freeze burst repaired (zero drift)</text>'
    )

    html = f"""
    <div style="padding:3px 6px; display:grid; grid-template-columns:1fr 1fr; gap:6px 10px; height:100%;">
      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">a</span>
          <span class="p-ttl">Calibrated PLC totalizer benchmark</span>
          <span class="p-sub">T<sub>PLC</sub> ≈ 0.958 s</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-line" style="color:#CBD5E1;"></span>Raw ∇<sub>t</sub>V<sub>obs</sub> (42 spikes)</span>
          <span class="leg-item"><span class="sw-dash" style="color:#0F172A;"></span>True Q<sub>true</sub></span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']}; border-top-width:2px;"></span><b>MPN Q̃<sub>O₂</sub></b></span>
        </div>
        {ax_a.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">b</span>
          <span class="p-ttl">Constrained Pareto selection of λ̃*</span>
          <span class="p-sub">30 s beat window</span>
        </div>
        <div class="leg-row">
          <span class="leg-item" style="color:{PAL['sapphire']};">● Flow RMSE vs. Q<sub>true</sub></span>
          <span class="leg-item" style="color:#B45309;">■ Steady beat spikes</span>
        </div>
        {ax_b.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">c</span>
          <span class="p-ttl">Att01 (6B03205) ~12 s beat elimination</span>
          <span class="p-sub">Regular heat</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-line" style="color:#CBD5E1;"></span>Raw finite difference</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']}; border-top-width:2px;"></span><b>MPN Q̃<sub>O₂</sub>(t)</b></span>
        </div>
        {ax_c.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">d</span>
          <span class="p-ttl">Att06 (6C02058) freeze-burst continuity</span>
          <span class="p-sub">7.15% drop</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-box" style="background:#FDE68A;"></span>Repaired freeze window</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['plum']}; border-top-width:2px;"></span><b>MPN Q̃<sub>O₂</sub>(t)</b></span>
        </div>
        {ax_d.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "q2_n4_synthetic_and_beat_elimination", width_in=6.75, height_in=3.55, png_dpi=420)


def build_q2_fig2_six_curves_pair() -> None:
    # Load all 10 primary blows (full 0.25s grid for exact group mean & min-max envelope!)
    dfs_pri = {}
    for tag, grp, short in TAGS_10:
        d = pd.read_csv(SIX_DIR / f"{tag}_six_curves_0p25s_full.csv")
        dfs_pri[tag] = (grp, short, d[d["segment_id"] == 0])

    spec_6 = [
        ("a", "Q_O2_m3s", "Lance O₂ flow, <i class='m'>Q̃</i><sub>O₂</sub>", "m³/s", (0, 6.8), [0, 3.4, 6.8]),
        ("b", "V_O2_seg_m3", "Cumulative O₂, <i class='m'>Ṽ</i><sub>O₂</sub>", "×10³ m³", (0, 3.7), [0, 1.8, 3.6]),
        ("c", "Q_CO2_m3s", "Off-gas CO₂ flow, <i class='m'>Q̃</i><sub>CO₂</sub>", "m³/s", (0, 29), [0, 14, 28]),
        ("d", "Q_CO_m3s", "Off-gas CO flow, <i class='m'>Q̃</i><sub>CO</sub>", "m³/s", (0, 68), [0, 34, 68]),
        ("e", "V_CO2_seg_m3", "Cumulative CO₂, <i class='m'>Ṽ</i><sub>CO₂</sub>", "×10³ m³", (0, 11.5), [0, 5, 10]),
        ("f", "V_CO_seg_m3", "Cumulative CO, <i class='m'>Ṽ</i><sub>CO</sub>", "×10³ m³", (0, 26), [0, 12, 24]),
    ]

    # --- Left subfigure: Nature-style Group Mean + Shaded Min–Max Envelope (ZERO 10-line spaghetti!) ---
    t_grid = np.linspace(0.0, 735.0, 295)  # 2.5 s common grid for crisp ensemble ribbon
    panels_all = []
    for idx, (let, col_k, ttl, unit, ylim, yt) in enumerate(spec_6):
        ax = SVGAxes(150, 102, (0, 750), ylim, margin=(31, 5, 24, 3))
        cid = ax.add_clip(f"ca10_{idx}")
        ax.draw_grid_and_axes(
            [0, 250, 500, 750],
            yt,
            xlabel="t_phys (s)" if idx >= 4 else "",
            ylabel=unit,
        )
        scale = 1e-3 if "10³" in unit else 1.0

        for grp_name, g_col in (("6B", PAL["sapphire"]), ("6C", PAL["vermilion"])):
            mats = []
            for tag, (grp, short, df_p) in dfs_pri.items():
                if grp != grp_name:
                    continue
                tp = df_p["t_phys_seg_s"].to_numpy()
                yv = df_p[col_k].to_numpy() * scale
                row_interp = np.interp(t_grid, tp, yv, right=np.nan)
                mats.append(row_interp)
                # Ultra-faint 14% background trace so individual heat span remains subtly visible without clutter
                ax.polyline(tp[::16], yv[::16], g_col, sw=0.45, opacity=0.14, clip_id=cid)

            arr_g = np.vstack(mats)
            valid_cnt = np.sum(np.isfinite(arr_g), axis=0)
            keep = valid_cnt >= 2
            tg_k = t_grid[keep]
            # Shaded group min-max envelope + bold haloed group-mean trajectory
            g_min = np.nanmin(arr_g[:, keep], axis=0)
            g_max = np.nanmax(arr_g[:, keep], axis=0)
            g_mean = np.nanmean(arr_g[:, keep], axis=0)
            ax.ribbon(tg_k, g_min, g_max, g_col, opacity=0.18, clip_id=cid)
            ax.polyline(tg_k, g_mean, g_col, sw=1.55, clip_id=cid, halo=True)

        panels_all.append(f"""
        <div class="panel">
          <div class="panel-hdr">
            <span class="p-let" style="font-size:9.0pt;">{let}</span>
            <span class="p-ttl" style="font-size:6.8pt;">{ttl}</span>
          </div>
          {ax.to_svg()}
        </div>
        """)

    html_all10 = f"""
    <div style="padding:3px 4px; display:flex; flex-direction:column; height:100%;">
      <div class="leg-row" style="justify-content:space-between; margin-bottom:2px; font-size:5.95pt;">
        <span><b>10-Heat Ensemble</b> (mean ± min–max band)</span>
        <span><b style="color:{PAL['sapphire']};">— 6B (n=4)</b> &nbsp; <b style="color:{PAL['vermilion']};">— 6C (n=6)</b></span>
      </div>
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:4px 6px; flex:1;">
        {''.join(panels_all)}
      </div>
    </div>
    """
    render_html_figure(html_all10, "q2_all10_six_curves_overview", width_in=3.32, height_in=4.05, png_dpi=500)

    # --- Right subfigure: Att05_6C02057_six_curves_official.pdf (3.32 x 3.85 in, broken axis //) ---
    d5_full = pd.read_csv(SIX_DIR / "Att05_6C02057_six_curves_0p25s_full.csv")
    d5_p = d5_full[d5_full["segment_id"] == 0].iloc[::6]
    d5_r = d5_full[d5_full["segment_id"] == 1]

    # Map primary [0..716.2] to x_plot [0..716.2], gap [716.2..765], reblow [0..32.8] magnified x2.5 to [765..847] for crisp visibility!
    panels_a5 = []
    a5_limits = [
        ("g", "Q_O2_m3s", "Lance O₂ flow, <i class='m'>Q̃</i><sub>O₂</sub>", "m³/s", (0, 6.2), [0, 3, 6], PAL["vermilion"]),
        ("h", "V_O2_cum_m3", "Cumulative O₂, <i class='m'>Ṽ</i><sub>O₂</sub>", "×10³ m³", (0, 3.75), [0, 1.8, 3.6], PAL["vermilion"]),
        ("i", "Q_CO2_m3s", "Off-gas CO₂ flow, <i class='m'>Q̃</i><sub>CO₂</sub>", "m³/s", (0, 28), [0, 14, 28], PAL["teal"]),
        ("j", "Q_CO_m3s", "Off-gas CO flow, <i class='m'>Q̃</i><sub>CO</sub>", "m³/s", (0, 68), [0, 34, 68], PAL["sapphire"]),
        ("k", "V_CO2_cum_m3", "Cumulative CO₂, <i class='m'>Ṽ</i><sub>CO₂</sub>", "×10³ m³", (0, 9.6), [0, 4.5, 9.0], PAL["teal"]),
        ("l", "V_CO_cum_m3", "Cumulative CO, <i class='m'>Ṽ</i><sub>CO</sub>", "×10³ m³", (0, 22.5), [0, 11, 22], PAL["sapphire"]),
    ]
    for idx, (let, col_k, ttl, unit, ylim, yt, col_c) in enumerate(a5_limits):
        ax = SVGAxes(150, 102, (0, 860), ylim, margin=(31, 5, 24, 3))
        cid = ax.add_clip(f"ca5_{idx}")
        ax.vband(720, 762, "#F1F5F9", 0.95, cid)
        ax.draw_grid_and_axes(
            [0, 350, 700, 830],
            yt,
            xtick_labels=["0", "350", "700", "30*"],
            xlabel="Primary (s) // Reblow* (s)" if idx >= 4 else "",
            ylabel=unit,
        )
        scale = 1e-3 if "10³" in unit else 1.0
        ax.polyline(d5_p["t_phys_seg_s"], d5_p[col_k] * scale, col_c, sw=1.25, clip_id=cid)
        # Reblow mapped to [765 .. 765 + 2.5 * t_reb]
        t_reb_plot = 765.0 + d5_r["t_phys_seg_s"].to_numpy() * 2.6
        ax.polyline(t_reb_plot, d5_r[col_k].to_numpy() * scale, PAL["plum"], sw=1.35, clip_id=cid)
        # Draw broken-axis '//' slash marks on bottom spine at x = 741
        bx = ax.tx(741)
        by = ax.mt + ax.ph
        ax.els.append(f'<line x1="{bx - 3:.1f}" y1="{by + 3:.1f}" x2="{bx + 1:.1f}" y2="{by - 3:.1f}" stroke="#0F172A" stroke-width="0.9"/>')
        ax.els.append(f'<line x1="{bx + 1:.1f}" y1="{by + 3:.1f}" x2="{bx + 5:.1f}" y2="{by - 3:.1f}" stroke="#0F172A" stroke-width="0.9"/>')

        panels_a5.append(f"""
        <div class="panel">
          <div class="panel-hdr">
            <span class="p-let" style="font-size:9.0pt;">{let}</span>
            <span class="p-ttl" style="font-size:6.8pt;">{ttl}</span>
          </div>
          {ax.to_svg()}
        </div>
        """)

    html_a5 = f"""
    <div style="padding:3px 4px; display:flex; flex-direction:column; height:100%;">
      <div class="leg-row" style="justify-content:space-between; margin-bottom:2px; font-size:6.1pt;">
        <span><b>Att05 (6C02057)</b> · 48.7% drop repaired</span>
        <span><b>— Primary</b> &nbsp; <b style="color:{PAL['plum']};">— Reblow* (//)</b></span>
      </div>
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:4px 6px; flex:1;">
        {''.join(panels_a5)}
      </div>
    </div>
    """
    render_html_figure(html_a5, "Att05_6C02057_six_curves_official", width_in=3.32, height_in=4.05, png_dpi=500)


def build_q2_fig3_delay_diagnostics() -> None:
    df_xc = pd.read_csv(TAB_DIR / "stageA_binned_xcorr_curves.csv")
    df_tb = pd.read_csv(TAB_DIR / "stageB_discrete_flow_delay_table.csv")
    df_lo = pd.read_csv(TAB_DIR / "stageB_loho_comparison.csv")
    df_a3 = pd.read_csv(SIX_DIR / "Att03_6B03270_six_curves_0p25s_full.csv")

    # --- Panel a: Stage A Model-free Natural-Episode XCorr (`Pair1` median_binary) ---
    p1_ms = df_xc[(df_xc["pair_id"] == "Pair1") & (df_xc["bin_type"] == "median_binary")]
    bins_u = list(p1_ms["bin_name"].unique())
    # Identify low-Q and high-Q bins by q_mean_m3s
    b_sorted = sorted(bins_u, key=lambda bn: float(p1_ms[p1_ms["bin_name"] == bn]["q_mean_m3s"].iloc[0]))
    d_low = p1_ms[p1_ms["bin_name"] == b_sorted[0]].sort_values("lag_s")
    d_hi = p1_ms[p1_ms["bin_name"] == b_sorted[-1]].sort_values("lag_s")

    ax_a = SVGAxes(312, 134, (15, 68), (-0.25, 0.72), margin=(34, 8, 23, 4))
    ca = ax_a.add_clip("ca_dl")
    ax_a.draw_grid_and_axes([20, 30, 40, 50, 60], [-0.2, 0.0, 0.2, 0.4, 0.6], xlabel="Candidate transport lag, τ (s)", ylabel="Pooled episode corr., r")
    ax_a.hline(0.0, "#94A3B8", sw=0.7, dash="2,2")
    ax_a.polyline(d_low["lag_s"], d_low["r_pooled"], PAL["sapphire"], sw=1.5, clip_id=ca)
    ax_a.polyline(d_hi["lag_s"], d_hi["r_pooled"], PAL["vermilion"], sw=1.5, clip_id=ca)
    # Peak markers at 48.5 s and 33.5 s
    pk_lo = d_low.loc[d_low["r_pooled"].idxmax()]
    pk_hi = d_hi.loc[d_hi["r_pooled"].idxmax()]
    ax_a.vline(float(pk_lo["lag_s"]), PAL["sapphire"], sw=0.95, dash="3,2")
    ax_a.vline(float(pk_hi["lag_s"]), PAL["vermilion"], sw=0.95, dash="3,2")
    ax_a.scatter([float(pk_lo["lag_s"])], [float(pk_lo["r_pooled"])], PAL["sapphire"], r=3.1)
    ax_a.scatter([float(pk_hi["lag_s"])], [float(pk_hi["r_pooled"])], PAL["vermilion"], r=3.1)
    ax_a.defs.append(
        '<marker id="arrDl" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto">'
        '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0F172A"/></marker>'
    )
    ya_s = ax_a.ty(0.56)
    ax_a.els.append(
        f'<line x1="{ax_a.tx(float(pk_lo["lag_s"]) - 0.8):.1f}" y1="{ya_s:.1f}" '
        f'x2="{ax_a.tx(float(pk_hi["lag_s"]) + 1.0):.1f}" y2="{ya_s:.1f}" stroke="#0F172A" stroke-width="1.1" marker-end="url(#arrDl)"/>'
    )
    ax_a.els.append(
        f'<text x="{ax_a.tx(41.0):.1f}" y="{ya_s - 4.5:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#0F172A">'
        f'48.5 → 33.5 s (Δτ = −15.0 s, p = 0.012)</text>'
    )

    # --- Panel b: Stage B Steady-State Delay Curves + 9-Fold LOHO Ribbon ---
    contract = json.loads((Q2_DIR / "q2_delay_q3_contract.json").read_text(encoding="utf-8"))
    gp = contract["global_params"]
    tau_inst = float(gp["tau_inst_s"])
    v_eff = float(gp["V_eff_m3"])
    q_base = float(gp["Q_base_m3s"])

    q_fine = np.linspace(2.35, 6.05, 150)
    td_ctot = tau_inst + v_eff / (q_base + q_fine)

    ax_b = SVGAxes(312, 134, (2.25, 6.10), (31.5, 54.5), margin=(34, 8, 23, 4))
    cb = ax_b.add_clip("cb_dl")
    ax_b.hband(49.5, 54.5, PAL["crimson"], 0.09, cb)
    ax_b.vband(5.85, 6.10, "#94A3B8", 0.18, cb)
    ax_b.draw_grid_and_axes([2.5, 3.5, 4.5, 5.5, 6.0], [34, 38, 42, 46, 50, 54], xlabel="Oxygen-lance flow, Q_O₂ (m³/s)", ylabel="Dead time, τ_dead (s)")
    ax_b.hline(49.5, PAL["crimson"], sw=0.85, dash="3,2")
    ax_b.els.append(f'<text x="{ax_b.tx(3.4):.1f}" y="{ax_b.ty(50.3):.1f}" font-size="6.8" font-weight="700" fill="{PAL["crimson"]}">Startup causal ceiling (49.5 s)</text>')

    ax_b.ribbon(df_tb["Q_O2_m3s"], df_tb["ci_tau_dead_loho_min_s"], df_tb["ci_tau_dead_loho_max_s"], PAL["vermilion"], 0.22, cb)
    ax_b.polyline(df_tb["Q_O2_m3s"], df_tb["ablation_inst_kQ_tau_s"], "#64748B", sw=1.15, dash="3,2", clip_id=cb)
    ax_b.polyline(df_tb["Q_O2_m3s"], df_tb["tau_dead_CO_s"], PAL["sapphire"], sw=1.15, dash="2,1.8", clip_id=cb)
    ax_b.polyline(df_tb["Q_O2_m3s"], df_tb["tau_dead_CO2_s"], PAL["teal"], sw=1.15, dash="4,2", clip_id=cb)
    ax_b.polyline(q_fine, td_ctot, PAL["vermilion"], sw=1.6, clip_id=cb)

    ax_b.els.append(
        f'<text x="{ax_b.tx(3.75):.1f}" y="{ax_b.ty(43.2):.1f}" font-size="7.1" font-weight="700" fill="{PAL["vermilion"]}">'
        f'<tspan font-style="italic">C</tspan><tspan font-size="5.3" dy="1.4">tot</tspan><tspan dy="-1.4">: 21.42 + 86.35/(0.85 + </tspan><tspan font-style="italic">Q</tspan><tspan font-size="5.3" dy="1.4">O₂</tspan><tspan dy="-1.4">)</tspan></text>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(2.42):.1f}" y="{ax_b.ty(53.0):.1f}" font-size="6.7" fill="#475569">Algebraic k/Q (violates ceiling)</text>'
    )

    # --- Panel c: Causal Backward Integral Continuity on Att03 (6B03270) across t = 72.7 s step ---
    d3_pri = df_a3[df_a3["segment_id"] == 0]
    t3_full = d3_pri["t_phys_seg_s"].to_numpy()
    q3_full = d3_pri["Q_O2_m3s"].to_numpy()
    tau_int3 = core.backward_volume_domain_dead_time(t3_full, q3_full, tau_inst, v_eff, q_base, prefilled=True)
    tau_kq3 = np.interp(q3_full, df_tb["Q_O2_m3s"].to_numpy(), df_tb["ablation_inst_kQ_tau_s"].to_numpy())

    w10 = (t3_full >= 67.7) & (t3_full <= 77.7)
    jump_int = float(np.ptp(tau_int3[w10]))
    jump_kq = float(np.ptp(tau_kq3[w10]))

    mask_w = (t3_full >= 35.0) & (t3_full <= 155.0)
    ax_c = SVGAxes(312, 130, (35, 155), (34.5, 53.5), margin=(34, 8, 23, 4))
    cc = ax_c.add_clip("cc_dl")
    ax_c.vband(67.7, 77.7, PAL["amber"], 0.18, cc)
    ax_c.draw_grid_and_axes([40, 60, 73, 100, 130, 155], [36, 40, 44, 48, 52], xlabel="Physical time on Att03, t (s)", ylabel="Backward lag, τ_dead(t) (s)")
    ax_c.polyline(t3_full[mask_w], tau_kq3[mask_w], "#64748B", sw=1.25, dash="3,2", clip_id=cc)
    ax_c.polyline(t3_full[mask_w], tau_int3[mask_w], PAL["vermilion"], sw=1.65, clip_id=cc, halo=True)
    ax_c.els.append(
        f'<text x="{ax_c.tx(80.5):.1f}" y="{ax_c.ty(50.8):.1f}" font-size="6.9" font-weight="700" fill="#9A3412">'
        f'10 s step jump: {jump_int:.2f} s (vs. {jump_kq:.2f} s k/Q cliff)</text>'
    )

    # --- Panel d: 9-Fold LOHO Out-of-Sample Bandpass Correlation ---
    df_9 = df_lo[df_lo["held_out_tag"] != "Att05_6C02057"].copy()
    models_d = [
        ("Zero lag (τ = 0)", "r_zero_coupled", "#94A3B8"),
        ("Constant lag", "r_const_coupled", PAL["sky"]),
        ("Constant FOPDT", "r_const_fopdt_coupled", PAL["sapphire"]),
        ("Integral FOPDT", "r_fopdt4_coupled", PAL["vermilion"]),
    ]
    n_m = len(models_d)
    ax_d = SVGAxes(312, 130, (-0.48, 0.85), (-0.55, n_m - 0.45), margin=(86, 10, 23, 4))
    y_pos_m = [n_m - 1 - i for i in range(n_m)]
    ax_d.draw_grid_and_axes(
        [-0.4, 0.0, 0.4, 0.8],
        y_pos_m,
        ytick_labels=[m[0] for m in models_d],
        xlabel="9-fold LOHO active bandpass correlation, r",
        grid_y=False,
    )
    ax_d.vline(0.0, "#64748B", sw=0.8, dash="2,2")
    ax_d.hband(-0.42, 0.42, PAL["vermilion"], 0.08)
    rng_d = np.random.default_rng(2026)
    for i, (mlbl, col_r, mcol) in enumerate(models_d):
        yp = y_pos_m[i]
        vals = df_9[col_r].to_numpy()
        mv = float(np.mean(vals))
        x0_z, x1_m = ax_d.tx(0.0), ax_d.tx(mv)
        lx, bw = min(x0_z, x1_m), abs(x1_m - x0_z)
        yb_t = ax_d.ty(yp + 0.23)
        yb_h = abs(ax_d.ty(yp - 0.23) - yb_t)
        ax_d.els.append(
            f'<rect x="{lx:.1f}" y="{yb_t:.1f}" width="{bw:.1f}" height="{yb_h:.1f}" rx="2" fill="{mcol}" fill-opacity="0.78"/>'
        )
        jit = rng_d.uniform(-0.12, 0.12, size=len(vals))
        ax_d.scatter(vals, np.full_like(vals, yp) + jit, "#0F172A", r=1.9, stroke="#FFFFFF", sw=0.4, opacity=0.65)
        fw = "700" if i == 3 else "400"
        tx_lbl = ax_d.tx(max(mv, float(np.max(vals)))) + 4.5 if mv >= 0 else ax_d.tx(0.11)
        ax_d.els.append(
            f'<text x="{tx_lbl:.1f}" y="{ax_d.ty(yp) + 2.6:.1f}" font-size="7.2" font-weight="{fw}" fill="#0F172A">{mv:+.3f}</text>'
        )
    ax_d.els.append(
        f'<rect x="{ax_d.tx(-0.45):.1f}" y="{ax_d.ty(0.35):.1f}" width="88" height="17" rx="2.5" '
        f'fill="#FFF7ED" stroke="{PAL["vermilion"]}" stroke-width="0.7"/>'
    )
    ax_d.els.append(
        f'<text x="{ax_d.tx(-0.45) + 44:.1f}" y="{ax_d.ty(0.35) + 11.5:.1f}" text-anchor="middle" '
        f'font-size="6.9" font-weight="700" fill="#9A3412">9/9 wins (p = 0.0020)</text>'
    )

    html_dl = f"""
    <div style="padding:3px 6px; display:grid; grid-template-columns:1fr 1fr; gap:6px 10px; height:100%;">
      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">a</span>
          <span class="p-ttl">Stage A model-free episode lag shift</span>
          <span class="p-sub">Pair 1 (zero MPN)</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span>Low Q<sub>O₂</sub> (48.5 s)</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']};"></span>High Q<sub>O₂</sub> (33.5 s)</span>
        </div>
        {ax_a.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">b</span>
          <span class="p-ttl">Stage B 3-channel delay law &amp; LOHO band</span>
          <span class="p-sub">T<sub>m</sub> = 3.5 s</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']}; border-top-width:2px;"></span><b>C<sub>tot</sub> (±LOHO)</b></span>
          <span class="leg-item"><span class="sw-dash" style="color:{PAL['sapphire']};"></span>CO</span>
          <span class="leg-item"><span class="sw-dash" style="color:{PAL['teal']};"></span>CO₂</span>
          <span class="leg-item"><span class="sw-dash" style="color:#64748B;"></span>k/Q</span>
        </div>
        {ax_b.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">c</span>
          <span class="p-ttl">Step-up continuity vs. algebraic k/Q cliff</span>
          <span class="p-sub">Att03 · 72.7 s step</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-dash" style="color:#64748B;"></span>Algebraic k/Q(t)</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']}; border-top-width:2px;"></span><b>Conserved integral FOPDT</b></span>
        </div>
        {ax_c.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">d</span>
          <span class="p-ttl">Out-of-sample 9-fold LOHO verification</span>
          <span class="p-sub">Wilcoxon test</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-box" style="background:{PAL['vermilion']};"></span>9-fold mean r̄</span>
          <span class="leg-item">● Held-out heat</span>
        </div>
        {ax_d.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html_dl, "q2_variable_flow_delay_diagnostics", width_in=6.75, height_in=3.65, png_dpi=420)


def build_q2_fig4_stoichiometry() -> None:
    # Load all 10 primary blows & compute lag-compensated instantaneous curves on Att03 (6B) and Att09 (6C)
    dfs_p = {}
    for tag, grp, short in TAGS_10:
        d = pd.read_csv(SIX_DIR / f"{tag}_six_curves_0p25s_full.csv")
        dfs_p[tag] = (grp, short, d[d["segment_id"] == 0])

    # --- Panel a & b: Cumulative V_CO(V_O2) and V_CO2(V_O2) across 3 regimes ---
    ax_a = SVGAxes(312, 132, (0, 3650), (0, 25.5), margin=(32, 8, 23, 14))
    ax_b = SVGAxes(312, 132, (0, 3650), (0, 11.2), margin=(32, 8, 23, 14))
    ca, cb = ax_a.add_clip("ca_st"), ax_b.add_clip("cb_st")

    for ax_i, ci, ymax in ((ax_a, ca, 25.5), (ax_b, cb, 11.2)):
        ax_i.vband(0, 250, "#FEF3C7", 0.45, ci)
        ax_i.vband(500, 2600, "#EFF6FF", 0.45, ci)
        ax_i.vband(2800, 3650, "#F1F5F9", 0.65, ci)
        # Regime labels along top margin
        ax_i.els.append(f'<text x="{ax_i.tx(125):.1f}" y="10.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="#9A3412">I: Si/Mn</text>')
        ax_i.els.append(f'<text x="{ax_i.tx(1550):.1f}" y="10.5" text-anchor="middle" font-size="6.6" font-weight="700" fill="#1E3A8A">II: Linear decarburization (R² &gt; 0.93–0.99)</text>')
        ax_i.els.append(f'<text x="{ax_i.tx(3225):.1f}" y="10.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="#475569">III: Tail</text>')

    ax_a.draw_grid_and_axes([0, 1000, 2000, 3000], [0, 8, 16, 24], xlabel="Cumulative lance O₂, V_O₂ (m³)", ylabel="Ṽ_CO (×10³ m³)")
    ax_b.draw_grid_and_axes([0, 1000, 2000, 3000], [0, 4, 8, 11], xlabel="Cumulative lance O₂, V_O₂ (m³)", ylabel="Ṽ_CO₂ (×10³ m³)")

    vo2_grid = np.linspace(0.0, 3450.0, 230)
    for grp_name, g_col in (("6B", PAL["sapphire"]), ("6C", PAL["amber"])):
        m_co, m_co2 = [], []
        for tag, (grp, short, dp) in dfs_p.items():
            if grp != grp_name or tag == "Att05_6C02057":
                continue
            vx = dp["V_O2_seg_m3"].to_numpy()
            y1 = dp["V_CO_seg_m3"].to_numpy() * 1e-3
            y2 = dp["V_CO2_seg_m3"].to_numpy() * 1e-3
            m_co.append(np.interp(vo2_grid, vx, y1, right=np.nan))
            m_co2.append(np.interp(vo2_grid, vx, y2, right=np.nan))
            ax_a.polyline(vx[::18], y1[::18], g_col, sw=0.45, opacity=0.18, clip_id=ca)
            ax_b.polyline(vx[::18], y2[::18], g_col, sw=0.45, opacity=0.18, clip_id=cb)
        a_co, a_co2 = np.vstack(m_co), np.vstack(m_co2)
        keep = np.sum(np.isfinite(a_co), axis=0) >= 2
        vg_k = vo2_grid[keep]
        ax_a.ribbon(vg_k, np.nanmin(a_co[:, keep], axis=0), np.nanmax(a_co[:, keep], axis=0), g_col, 0.20, ca)
        ax_a.polyline(vg_k, np.nanmean(a_co[:, keep], axis=0), g_col, sw=1.50, clip_id=ca, halo=True)
        ax_b.ribbon(vg_k, np.nanmin(a_co2[:, keep], axis=0), np.nanmax(a_co2[:, keep], axis=0), g_col, 0.20, cb)
        ax_b.polyline(vg_k, np.nanmean(a_co2[:, keep], axis=0), g_col, sw=1.50, clip_id=cb, halo=True)

    # Overlay Att05 (48.7% drop) distinctly inside the 6C shaded manifold
    sub5 = dfs_p["Att05_6C02057"][2].iloc[::10]
    ax_a.polyline(sub5["V_O2_seg_m3"], sub5["V_CO_seg_m3"] * 1e-3, "#B91C1C", sw=1.6, dash="4,2", clip_id=ca)
    ax_b.polyline(sub5["V_O2_seg_m3"], sub5["V_CO2_seg_m3"] * 1e-3, "#B91C1C", sw=1.6, dash="4,2", clip_id=cb)

    ax_a.els.append(
        f'<rect x="{ax_a.tx(1680):.1f}" y="{ax_a.ty(4.8):.1f}" width="150" height="15" rx="2.5" '
        f'fill="#FFF1F2" stroke="#B91C1C" stroke-width="0.65"/>'
    )
    ax_a.els.append(
        f'<text x="{ax_a.tx(1680) + 75:.1f}" y="{ax_a.ty(4.8) + 10.3:.1f}" text-anchor="middle" font-size="6.7" font-weight="700" fill="#B91C1C">'
        f'Att05 (48.7% drop) on 6C manifold</text>'
    )

    # --- Panel c & d: Unaligned vs Integral-Lag-Compensated Q_CO(V_O2) & Q_CO2(V_O2) on Att03 & Att09 ---
    ax_c = SVGAxes(312, 128, (0, 3550), (0, 72), margin=(32, 8, 23, 4))
    ax_d = SVGAxes(312, 128, (0, 3550), (0, 28), margin=(32, 8, 23, 4))
    cc, cd = ax_c.add_clip("cc_st"), ax_d.add_clip("cd_st")
    ax_c.draw_grid_and_axes([0, 500, 1500, 2500, 3500], [0, 20, 40, 65], xlabel="Cumulative lance O₂, V_O₂ (m³)", ylabel="Q̃_CO (m³/s)")
    ax_d.draw_grid_and_axes([0, 500, 1500, 2500, 3500], [0, 10, 20, 28], xlabel="Cumulative lance O₂, V_O₂ (m³)", ylabel="Q̃_CO₂ (m³/s)")

    gp_st = json.loads((Q2_DIR / "q2_delay_q3_contract.json").read_text(encoding="utf-8"))["global_params"]
    for tag, col_c in (("Att03_6B03270", PAL["sapphire"]), ("Att09_6C02107", PAL["vermilion"])):
        dp = dfs_p[tag][2]
        t_arr = dp["t_phys_seg_s"].to_numpy()
        vo2 = dp["V_O2_seg_m3"].to_numpy()
        q_co = dp["Q_CO_m3s"].to_numpy()
        q_co2 = dp["Q_CO2_m3s"].to_numpy()
        t_al = core.forward_volume_domain_arrival_time(
            t_arr,
            dp["Q_O2_m3s"].to_numpy(),
            float(gp_st["tau_inst_s"]),
            float(gp_st["V_eff_m3"]),
            float(gp_st["Q_base_m3s"]),
        )
        valid = np.isfinite(t_al) & (t_al <= t_arr[-1])
        q_co_al = np.interp(t_al[valid], t_arr, q_co)
        q_co2_al = np.interp(t_al[valid], t_arr, q_co2)

        ax_c.polyline(vo2[::8], q_co[::8], col_c, sw=0.85, dash="2,2", opacity=0.48, clip_id=cc)
        ax_c.polyline(vo2[valid][::8], q_co_al[::8], col_c, sw=1.35, clip_id=cc)
        ax_d.polyline(vo2[::8], q_co2[::8], col_c, sw=0.85, dash="2,2", opacity=0.48, clip_id=cd)
        ax_d.polyline(vo2[valid][::8], q_co2_al[::8], col_c, sw=1.35, clip_id=cd)

    ax_c.els.append(
        f'<rect x="{ax_c.tx(80):.1f}" y="{ax_c.ty(69):.1f}" width="150" height="15" rx="2.5" '
        f'fill="#FFF7ED" stroke="{PAL["vermilion"]}" stroke-width="0.65"/>'
    )
    ax_c.els.append(
        f'<text x="{ax_c.tx(80) + 75:.1f}" y="{ax_c.ty(69) + 10.3:.1f}" text-anchor="middle" '
        f'font-size="6.8" font-weight="700" fill="#9A3412">← Ignition shift: 145 → 28 m³ O₂</text>'
    )

    html_st = f"""
    <div style="padding:3px 6px; display:grid; grid-template-columns:1fr 1fr; gap:6px 10px; height:100%;">
      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">a</span>
          <span class="p-ttl">Cumulative CO vs. oxygen consumption</span>
          <span class="p-sub">All 10 heats</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span>6B (4 heats)</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['amber']};"></span>6C (5 heats)</span>
          <span class="leg-item"><span class="sw-dash" style="color:#B91C1C;"></span><b>Att05</b></span>
        </div>
        {ax_a.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">b</span>
          <span class="p-ttl">Cumulative CO₂ vs. oxygen consumption</span>
          <span class="p-sub">All 10 heats</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-box" style="background:#FEF3C7;"></span>Si/Mn</span>
          <span class="leg-item"><span class="sw-box" style="background:#DBEAFE;"></span>Main linear</span>
          <span class="leg-item"><span class="sw-box" style="background:#E2E8F0;"></span>Diffusion tail</span>
        </div>
        {ax_b.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">c</span>
          <span class="p-ttl">Lag-aligned instantaneous Q̃<sub>CO</sub>(V<sub>O₂</sub>)</span>
          <span class="p-sub">Att03 &amp; Att09</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-dash" style="color:#64748B;"></span>Unaligned</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span><b>Att03 (6B)</b></span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']};"></span><b>Att09 (6C)</b></span>
        </div>
        {ax_c.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">d</span>
          <span class="p-ttl">Lag-aligned instantaneous Q̃<sub>CO₂</sub>(V<sub>O₂</sub>)</span>
          <span class="p-sub">Att03 &amp; Att09</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-dash" style="color:#64748B;"></span>Unaligned</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span><b>Att03 (6B)</b></span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']};"></span><b>Att09 (6C)</b></span>
        </div>
        {ax_d.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html_st, "q2_oxygen_fluegas_relationships", width_in=6.75, height_in=3.55, png_dpi=420)


if __name__ == "__main__":
    build_q2_fig1_mpn_beat()
    build_q2_fig2_six_curves_pair()
    build_q2_fig3_delay_diagnostics()
    build_q2_fig4_stoichiometry()
