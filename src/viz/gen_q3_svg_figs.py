# -*- coding: utf-8 -*-
"""
Generate Problem 3 Infinite-Resolution Vector PDF + High-DPI PNG Figures via `svg_pdf_engine`:
  1. fig_q3_01_dual_modal_complementarity.pdf (.png)       [6.75 x 2.38 in]
  2. fig_q3_02_sobolev_invariance_att06_rescue.pdf (.png)  [6.75 x 2.42 in]
  3. fig_q3_03_important_note_matrix_and_moe.pdf (.png)    [6.75 x 2.52 in]
  4. fig_q3_04_all10_realtime_predictions.pdf (.png)       [6.75 x 6.15 in]
  5. fig_q3_05_hard_heats_and_reblow_diagnostics.pdf (.png)[6.75 x 2.38 in]
  6. fig_q3_06_probe_lifespan_pareto.pdf (.png)            [6.75 x 2.45 in]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.svg_pdf_engine import PAL, SVGAxes, render_html_figure

Q3_DIR = ROOT / "results" / "q3"
Q3_TAB = Q3_DIR / "tables"

TAGS_10 = [
    ("Att01_6B03205", "a", "Att01", "6B03205", "6B"),
    ("Att02_6B03206", "b", "Att02", "6B03206", "6B"),
    ("Att03_6B03270", "c", "Att03", "6B03270", "6B"),
    ("Att04_6B03271", "d", "Att04", "6B03271", "6B"),
    ("Att05_6C02057", "e", "Att05", "6C02057", "6C"),
    ("Att06_6C02058", "f", "Att06", "6C02058", "6C"),
    ("Att07_6C02059", "g", "Att07", "6C02059", "6C"),
    ("Att08_6C02060", "h", "Att08", "6C02060", "6C"),
    ("Att09_6C02107", "i", "Att09", "6C02107", "6C"),
    ("Att10_6C02108", "j", "Att10", "6C02108", "6C"),
]


def build_q3_01_complementarity(js: dict) -> None:
    # --- Panel a: Variable-flow time alignment across 72s lance step on Att08 ---
    st = js["att08_step_alignment_demo"]
    t_m = np.array(st["t_m"])
    q_o2 = np.array(st["q_o2"])
    q_raw = np.array(st["q_co2_raw"])
    t_pri = np.array(st["t_pri"])
    q_al = np.array(st["q_co2_q2_aligned"])

    m25 = t_m <= 215.0
    m05 = t_pri <= 215.0

    ax_a = SVGAxes(206, 134, (0, 215), (0, 24.5), margin=(30, 6, 23, 4))
    ca = ax_a.add_clip("cq3_1a")
    ax_a.vband(67.8, 77.8, PAL["amber"], 0.16, ca)
    ax_a.draw_grid_and_axes([0, 72, 140, 210], [0, 8, 16, 24], xlabel="Mouth time on Att08, t (s)", ylabel="Flow (m³/s)")
    # Scale Q_O2 x3 for clean co-plotting reference
    ax_a.polyline(t_m[m25][::2], q_o2[m25][::2] * 3.0, PAL["sapphire"], sw=1.05, dash="2,1.8", opacity=0.80, clip_id=ca)
    ax_a.polyline(t_m[m25][::2], q_raw[m25][::2], "#64748B", sw=1.15, dash="3.5,2", clip_id=ca)
    ax_a.polyline(t_pri[m05], q_al[m05], PAL["teal"], sw=1.55, clip_id=ca)
    ax_a.defs.append(
        '<marker id="arrQ31" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{PAL["teal"]}"/></marker>'
    )
    ya = ax_a.ty(8.5)
    ax_a.els.append(
        f'<line x1="{ax_a.tx(128):.1f}" y1="{ya:.1f}" x2="{ax_a.tx(86):.1f}" y2="{ya:.1f}" '
        f'stroke="{PAL["teal"]}" stroke-width="1.15" marker-end="url(#arrQ31)"/>'
    )
    ax_a.els.append(
        f'<text x="{ax_a.tx(108):.1f}" y="{ax_a.ty(21.8):.1f}" text-anchor="middle" font-size="6.8" font-weight="700" fill="#065F46">'
        f'36–48 s lag removed</text>'
    )

    # --- Panel b: Welch Power Spectral Density (Att08) ---
    ps = js["psd_example_att08"]
    fr = np.array(ps["freq_hz"])
    pf = np.maximum(np.array(ps["psd_flame"]), 1e-7)
    pg = np.maximum(np.array(ps["psd_gas"]), 1e-7)
    fc = float(js["fc_raman_hz"])  # 0.04547 Hz
    mk = fr >= 0.003

    ax_b = SVGAxes(206, 134, (0.003, 1.0), (1e-6, 3e2), margin=(34, 6, 23, 4), xscale="log", yscale="log")
    cb = ax_b.add_clip("cq3_1b")
    ax_b.vband(fc, 1.0, PAL["vermilion"], 0.09, cb)
    ax_b.draw_grid_and_axes(
        [0.01, 0.1, 1.0],
        [1e-5, 1e-3, 1e-1, 10.0],
        xtick_labels=["10⁻²", "10⁻¹", "10⁰"],
        ytick_labels=["10⁻⁵", "10⁻³", "10⁻¹", "10¹"],
        xlabel="Frequency, f (Hz, log)",
        ylabel="Normalized PSD",
    )
    ax_b.vline(fc, "#334155", sw=0.95, dash="3,2")
    ax_b.polyline(fr[mk], pg[mk], PAL["sapphire"], sw=1.25, clip_id=cb)
    ax_b.polyline(fr[mk], pf[mk], PAL["vermilion"], sw=1.40, clip_id=cb)
    ax_b.els.append(
        f'<rect x="{ax_b.tx(0.062):.1f}" y="{ax_b.ty(140):.1f}" width="88" height="25" rx="3" '
        f'fill="#FFF7ED" stroke="{PAL["vermilion"]}" stroke-width="0.65"/>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(0.062) + 44:.1f}" y="{ax_b.ty(140) + 10.5:.1f}" text-anchor="middle" font-size="6.8" font-weight="700" fill="#9A3412">'
        f'<tspan font-style="italic">f</tspan> &gt; <tspan font-style="italic">f</tspan><tspan font-size="5.2" dy="1.3">c</tspan><tspan dy="-1.3">: 287.7× power</tspan></text>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(0.062) + 44:.1f}" y="{ax_b.ty(140) + 20.5:.1f}" text-anchor="middle" font-size="6.4" fill="#475569">'
        f'81.3% vs. 0.28% gas</text>'
    )

    # --- Panel c: 10-fold LOHO Alignment Ablation ---
    df_al = pd.read_csv(Q3_TAB / "q3_complementarity_alignment_ablation.csv")
    lbls_c = ["Zero lag\n(τ = 0)", "Const lag\n(LOHO)", "Integral\nFOPDT"]
    r2_co2 = df_al["Full_CO2_R2"].to_numpy()
    st_rmse = df_al["SelfTarget_Inst_15_150s_CO2_RMSE_m3s"].to_numpy()

    ax_c = SVGAxes(206, 134, (0.0, 1.0), (-0.5, 2.5), margin=(54, 8, 23, 4))
    y_pos_c = [2, 1, 0]
    ax_c.draw_grid_and_axes(
        [0.0, 0.25, 0.50, 0.75, 1.0],
        y_pos_c,
        ytick_labels=["Zero (τ=0)", "Const lag", "Int. FOPDT"],
        xlabel="Full CO₂ R̄² (bars) & step RMSE",
        grid_y=False,
    )
    ax_c.hband(-0.42, 0.42, PAL["teal"], 0.10)
    bcols = ["#94A3B8", PAL["sapphire"], PAL["teal"]]
    for i in range(3):
        yp = y_pos_c[i]
        rv = float(r2_co2[i])
        sv = float(st_rmse[i])
        yt_b = ax_c.ty(yp + 0.22)
        yh_b = abs(ax_c.ty(yp - 0.22) - yt_b)
        ax_c.els.append(
            f'<rect x="{ax_c.tx(0.0):.1f}" y="{yt_b:.1f}" width="{ax_c.tx(rv) - ax_c.tx(0.0):.1f}" '
            f'height="{yh_b:.1f}" rx="2" fill="{bcols[i]}" fill-opacity="0.82"/>'
        )
        fw = "700" if i == 2 else "400"
        ax_c.els.append(
            f'<text x="{ax_c.tx(rv) + 3.5:.1f}" y="{ax_c.ty(yp) - 1.0:.1f}" font-size="6.8" font-weight="{fw}" fill="#0F172A">'
            f'R̄²={rv:.3f}</text>'
        )
        ax_c.els.append(
            f'<text x="{ax_c.tx(rv) + 3.5:.1f}" y="{ax_c.ty(yp) + 7.5:.1f}" font-size="6.3" fill="{PAL["vermilion"]}" font-weight="{fw}">'
            f'Step {sv:.2f}</text>'
        )
    ax_c.els.append(
        f'<text x="{ax_c.tx(0.98):.1f}" y="{ax_c.ty(2.25):.1f}" text-anchor="end" font-size="6.6" font-weight="700" fill="#065F46">'
        f'Wilcoxon p = 0.0020</text>'
    )

    html = f"""
    <div style="padding:3px 5px; display:grid; grid-template-columns:1fr 1fr 1fr; gap:7px; height:100%;">
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">a</span><span class="p-ttl">Step-up lag alignment</span></div>
        <div class="leg-row" style="font-size:6.0pt; gap:5px;">
          <span class="leg-item"><span class="sw-dash" style="color:#64748B;"></span>Raw CO₂</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['teal']};"></span><b>Aligned</b></span>
          <span class="leg-item"><span class="sw-dash" style="color:{PAL['sapphire']};"></span>3Q<sub>O₂</sub></span>
        </div>
        {ax_a.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">b</span><span class="p-ttl">Welch spectral bandwidth</span></div>
        <div class="leg-row" style="font-size:6.0pt; gap:5px;">
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']};"></span><b>Mouth flame</b></span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span>Raman gas</span>
        </div>
        {ax_b.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">c</span><span class="p-ttl">10-fold LOHO alignment gain</span></div>
        <div class="leg-row" style="font-size:6.0pt; gap:5px;">
          <span class="leg-item"><span class="sw-box" style="background:{PAL['teal']};"></span>Full CO₂ R̄²</span>
          <span class="leg-item" style="color:{PAL['vermilion']};">Self-target RMSE</span>
        </div>
        {ax_c.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "fig_q3_01_dual_modal_complementarity", width_in=6.75, height_in=2.38, png_dpi=420)


def build_q3_02_sobolev(js: dict) -> None:
    op = js["att06_optical_rescue"]
    wl = np.array(op["wl_em"])
    r6 = np.maximum(np.array(op["raw_mean_att06"]), 1.0)
    r8 = np.maximum(np.array(op["raw_mean_att08_6c"]), 1.0)
    r2 = np.maximum(np.array(op["raw_mean_att02_6b"]), 1.0)
    p6 = np.array(op["R_psi_att06"])
    p8 = np.array(op["R_psi_att08_6c"])
    p2 = np.array(op["R_psi_att02_6b"])

    # --- Panel a: Raw log-intensity collapse & Mie reddening ---
    ax_a = SVGAxes(206, 136, (435, 1015), (200, 52000), margin=(34, 6, 23, 4), yscale="log")
    ca = ax_a.add_clip("cq3_2a")
    ax_a.draw_grid_and_axes(
        [450, 600, 767, 950],
        [300, 1000, 10000, 40000],
        ytick_labels=["300", "10³", "10⁴", "4×10⁴"],
        xlabel="Wavelength, λ (nm)",
        ylabel="Mean raw counts (log)",
    )
    ax_a.polyline(wl[::3], r2[::3], PAL["sapphire"], sw=1.2, clip_id=ca)
    ax_a.polyline(wl[::3], r8[::3], PAL["teal"], sw=1.2, clip_id=ca)
    ax_a.polyline(wl[::3], r6[::3], PAL["vermilion"], sw=1.45, clip_id=ca)
    ax_a.els.append(
        f'<text x="{ax_a.tx(715):.1f}" y="{ax_a.ty(820):.1f}" text-anchor="middle" font-size="6.9" font-weight="700" fill="{PAL["vermilion"]}">'
        f'Att06: 10× dust loss + Mie tilt</text>'
    )

    # --- Panel b: Sobolev W_2^2 Invariant Line Residual R_psi ---
    rmax = 0.50
    rmin = min(-0.10, float(min(np.min(p2), np.min(p8), np.min(p6))) * 1.15)
    ax_b = SVGAxes(206, 136, (435, 1015), (rmin, rmax), margin=(34, 6, 23, 4))
    cb = ax_b.add_clip("cq3_2b")
    ax_b.draw_grid_and_axes(
        [450, 589, 767, 950],
        [0.0, round(rmax * 0.4, 2), round(rmax * 0.8, 2)],
        xlabel="Wavelength, λ (nm)",
        ylabel="Line residual, <tspan font-style='italic'>R</tspan><tspan font-size='6.0' dy='1.6'>ψ</tspan><tspan dy='-1.6'></tspan>",
    )
    ax_b.hline(0.0, "#94A3B8", sw=0.7, dash="2,2")
    ax_b.polyline(wl[::2], p2[::2], PAL["sapphire"], sw=1.15, opacity=0.88, clip_id=cb)
    ax_b.polyline(wl[::2], p8[::2], PAL["teal"], sw=1.15, opacity=0.88, clip_id=cb)
    ax_b.polyline(wl[::2], p6[::2], PAL["vermilion"], sw=1.25, dash="2.5,1.5", clip_id=cb)
    pk_na = float(np.max(p6[(wl >= 580) & (wl <= 600)]))
    pk_k = float(np.max(p6[(wl >= 760) & (wl <= 776)]))
    ax_b.els.append(f'<text x="{ax_b.tx(589):.1f}" y="{ax_b.ty(pk_na) - 4.0:.1f}" text-anchor="middle" font-size="6.7" font-weight="700" fill="#334155">Na I</text>')
    ax_b.els.append(f'<text x="{ax_b.tx(770):.1f}" y="{ax_b.ty(pk_k) - 4.0:.1f}" text-anchor="middle" font-size="6.8" font-weight="700" fill="#9A3412">K I doublet</text>')
    bx_6 = ax_b.ml + ax_b.pw - 86.0
    ax_b.els.append(
        f'<rect x="{bx_6:.1f}" y="{ax_b.ty(rmax * 0.94):.1f}" width="84" height="15" rx="2.5" '
        f'fill="#ECFDF5" stroke="{PAL["teal"]}" stroke-width="0.65"/>'
    )
    ax_b.els.append(
        f'<text x="{bx_6 + 42:.1f}" y="{ax_b.ty(rmax * 0.94) + 10.3:.1f}" text-anchor="middle" font-size="6.4" font-weight="700" fill="#065F46">'
        f'Att06 CO₂ R² = 0.881</text>'
    )

    # --- Panel c: 10/10 Zero-Label Converter Routing Trajectories pi_6C(t) ---
    ax_c = SVGAxes(206, 136, (0, 740), (0.0, 1.0), margin=(36, 6, 23, 4))
    cc = ax_c.add_clip("cq3_2c")
    ax_c.hband(0.5, 1.0, PAL["vermilion"], 0.06, cc)
    ax_c.hband(0.0, 0.5, PAL["sapphire"], 0.06, cc)
    ax_c.draw_grid_and_axes(
        [0, 250, 500, 740],
        [0.0, 0.25, 0.50, 0.75, 1.0],
        xlabel="Causal prefix time, t (s)",
        ylabel="Posterior <tspan font-style='italic'>π̂</tspan><tspan font-size='6.0' dy='1.6'>6C</tspan><tspan dy='-1.6'>(t)</tspan>",
    )
    ax_c.hline(0.5, "#334155", sw=0.95, dash="3.5,2")
    for tag, _, short, _, grp in TAGS_10:
        tr = js["trajectories"][tag]
        tp = np.array(tr["t_pri"])[::6]
        pi = np.array(tr["pi_6c"])[::6]
        col = PAL["sapphire"] if grp == "6B" else PAL["vermilion"]
        sw = 1.45 if short in ("Att05", "Att06") else 0.95
        ax_c.polyline(tp, pi, col, sw=sw, opacity=0.85, clip_id=cc)

    ax_c.els.append(f'<text x="{ax_c.tx(380):.1f}" y="{ax_c.ty(0.92):.1f}" text-anchor="middle" font-size="6.9" font-weight="700" fill="#9A3412">6C routed (6/6, Att05–10)</text>')
    ax_c.els.append(f'<text x="{ax_c.tx(380):.1f}" y="{ax_c.ty(0.05):.1f}" text-anchor="middle" font-size="6.9" font-weight="700" fill="#1E3A8A">6B routed (4/4, Att01–04)</text>')

    html = f"""
    <div style="padding:3px 5px; display:grid; grid-template-columns:1fr 1fr 1fr; gap:7px; height:100%;">
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">a</span><span class="p-ttl">Raw 10× fouling &amp; Mie tilt</span></div>
        <div class="leg-row" style="font-size:6.0pt; gap:5px;">
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span>Att02 (6B)</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['teal']};"></span>Att08 (6C)</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']};"></span><b>Att06</b></span>
        </div>
        {ax_a.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">b</span><span class="p-ttl">Sobolev W<sub>2</sub><sup>2</sup> line invariance</span></div>
        <div class="leg-row" style="font-size:6.0pt; gap:5px;">
          <span>Rocke–Durbin VST + Λ<sub>c</sub> = 62 nm</span>
        </div>
        {ax_b.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">c</span><span class="p-ttl">Zero-label vessel routing</span></div>
        <div class="leg-row" style="font-size:6.0pt; gap:5px;">
          <span><b>10/10 (100%)</b> unseen heat accuracy</span>
        </div>
        {ax_c.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "fig_q3_02_sobolev_invariance_att06_rescue", width_in=6.75, height_in=2.42, png_dpi=420)


def build_q3_03_important_note() -> None:
    # --- Panel a: 10x10 Single-Heat CO R2 Transfer Matrix (Nature Communications Fig. 2 style!) ---
    df_m = pd.read_csv(Q3_TAB / "q3_single_heat_10x10_matrix.csv")
    cols_co = [f"CO_Att{i:02d}" for i in range(1, 11)]
    mat = df_m[cols_co].to_numpy()  # 10x10

    # Render crisp vector 10x10 matrix SVG (206 x 146)
    x0_m, y0_m, cell = 28.0, 16.0, 11.8
    m_els = []
    # Viridis/YlGnBu-inspired clean sequential color ramp on [0.20 .. 1.00]
    def _val_to_rgb(v: float) -> tuple[str, str]:
        u = max(0.0, min(1.0, (v - 0.25) / 0.75))
        # Interpolate from soft cream (#FEF9C3) -> teal (#2DD4BF) -> deep navy (#1E3A8A)
        if u < 0.5:
            t = u * 2.0
            r = int(254 * (1 - t) + 56 * t)
            g = int(249 * (1 - t) + 189 * t)
            b = int(195 * (1 - t) + 248 * t)
        else:
            t = (u - 0.5) * 2.0
            r = int(56 * (1 - t) + 23 * t)
            g = int(189 * (1 - t) + 58 * t)
            b = int(248 * (1 - t) + 138 * t)
        txt = "#FFFFFF" if u > 0.58 else "#0F172A"
        return f"#{r:02X}{g:02X}{b:02X}", txt

    for ri in range(10):
        lbl_r = f"A{ri+1:02d}"
        rc_lbl = PAL["sapphire"] if ri < 4 else PAL["vermilion"]
        m_els.append(
            f'<text x="{x0_m - 2.5:.1f}" y="{y0_m + (ri + 0.68) * cell:.1f}" text-anchor="end" '
            f'font-size="6.1" font-weight="700" fill="{rc_lbl}">{lbl_r}</text>'
        )
        m_els.append(
            f'<text x="{x0_m + (ri + 0.5) * cell:.1f}" y="{y0_m - 2.5:.1f}" text-anchor="middle" '
            f'font-size="5.8" font-weight="700" fill="{rc_lbl}">{ri+1}</text>'
        )
        for ci in range(10):
            val = float(mat[ri, ci])
            fc_hex, tc_hex = _val_to_rgb(val)
            cx = x0_m + ci * cell
            cy = y0_m + ri * cell
            m_els.append(
                f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                f'fill="{fc_hex}" stroke="#FFFFFF" stroke-width="0.45"/>'
            )
            s_val = ".99" if val >= 0.99 else f"{val:.2f}".lstrip("0")
            if val < 0:
                s_val = f"{val:.1f}"
            m_els.append(
                f'<text x="{cx + cell/2:.1f}" y="{cy + cell*0.68:.1f}" text-anchor="middle" '
                f'font-size="4.8" fill="{tc_hex}">{s_val}</text>'
            )

    # Nature Communications Fig. 2 style colored block borders around 6B (4x4) and 6C (6x6)
    m_els.append(
        f'<rect x="{x0_m:.1f}" y="{y0_m:.1f}" width="{4 * cell:.1f}" height="{4 * cell:.1f}" '
        f'fill="none" stroke="{PAL["sapphire"]}" stroke-width="1.5"/>'
    )
    m_els.append(
        f'<rect x="{x0_m + 4 * cell:.1f}" y="{y0_m + 4 * cell:.1f}" width="{6 * cell:.1f}" height="{6 * cell:.1f}" '
        f'fill="none" stroke="{PAL["vermilion"]}" stroke-width="1.5"/>'
    )
    m_els.append(
        f'<text x="{x0_m + 5 * cell:.1f}" y="{y0_m + 10 * cell + 10.5:.1f}" text-anchor="middle" '
        f'font-size="7.2" fill="#1E293B">Test heat index (1–4: 6B, 5–10: 6C)</text>'
    )
    # Mini right-side summary badges next to matrix
    rx_b = x0_m + 10 * cell + 5
    m_els.append(f'<text x="{rx_b:.1f}" y="{y0_m + 18:.1f}" font-size="6.4" font-weight="700" fill="#0F172A">90 pairs:</text>')
    m_els.append(f'<text x="{rx_b:.1f}" y="{y0_m + 29:.1f}" font-size="6.3" fill="#334155">CO R̄²</text>')
    m_els.append(f'<text x="{rx_b:.1f}" y="{y0_m + 38:.1f}" font-size="6.8" font-weight="700" fill="{PAL["sapphire"]}">0.764</text>')
    m_els.append(f'<text x="{rx_b:.1f}" y="{y0_m + 53:.1f}" font-size="6.3" fill="#334155">CO₂ R̄²</text>')
    m_els.append(f'<text x="{rx_b:.1f}" y="{y0_m + 62:.1f}" font-size="6.8" font-weight="700" fill="{PAL["vermilion"]}">0.288</text>')
    m_els.append(f'<text x="{rx_b:.1f}" y="{y0_m + 78:.1f}" font-size="6.1" fill="#64748B">Raw S0a:</text>')
    m_els.append(f'<text x="{rx_b:.1f}" y="{y0_m + 87:.1f}" font-size="6.4" font-weight="700" fill="#B91C1C">−0.971</text>')

    svg_a = f'<svg width="196" height="146" viewBox="0 0 196 146">{"".join(m_els)}</svg>'

    # --- Panel b: 3-Row Base-Learner Nonlinearity Audit ---
    df_bl = pd.read_csv(Q3_TAB / "q3_base_learner_3row_selection.csv")
    bl_names = ["FuncRidge\n(73-D)", "Matérn GPR\n(17-D)", "ExtraTrees\n(73-D)"]
    ax_b = SVGAxes(192, 140, (0.50, 0.96), (-0.5, 2.5), margin=(54, 8, 23, 4))
    yb_pos = [2, 1, 0]
    ax_b.draw_grid_and_axes(
        [0.55, 0.70, 0.85],
        yb_pos,
        ytick_labels=["FuncRidge", "Matérn GPR", "ExtraTrees"],
        xlabel="10-fold LOHO mean R̄²",
        grid_y=False,
    )
    ax_b.hband(-0.42, 0.42, PAL["teal"], 0.09)
    for i in range(3):
        yp = yb_pos[i]
        v_co = float(df_bl.loc[i, "Mean_CO_R2"])
        v_co2 = float(df_bl.loc[i, "Mean_CO2_R2"])
        yc1, yc2 = yp + 0.15, yp - 0.15
        ax_b.els.append(f'<line x1="{ax_b.tx(0.50):.1f}" y1="{ax_b.ty(yc1):.1f}" x2="{ax_b.tx(v_co):.1f}" y2="{ax_b.ty(yc1):.1f}" stroke="{PAL["sapphire"]}" stroke-width="1.4"/>')
        ax_b.scatter([v_co], [yc1], PAL["sapphire"], r=2.8)
        ax_b.els.append(f'<line x1="{ax_b.tx(0.50):.1f}" y1="{ax_b.ty(yc2):.1f}" x2="{ax_b.tx(v_co2):.1f}" y2="{ax_b.ty(yc2):.1f}" stroke="{PAL["teal"]}" stroke-width="1.4"/>')
        ax_b.scatter([v_co2], [yc2], PAL["teal"], r=2.7, marker="diamond")
        fw = "700" if i == 2 else "400"
        ax_b.els.append(f'<text x="{ax_b.tx(v_co) + 3.5:.1f}" y="{ax_b.ty(yc1) + 2.4:.1f}" font-size="6.8" font-weight="{fw}" fill="{PAL["sapphire"]}">{v_co:.3f}</text>')
        ax_b.els.append(f'<text x="{ax_b.tx(v_co2) + 3.5:.1f}" y="{ax_b.ty(yc2) + 2.5:.1f}" font-size="6.8" font-weight="{fw}" fill="#065F46">{v_co2:.3f}</text>')
    ax_b.els.append(f'<text x="{ax_b.tx(0.94):.1f}" y="{ax_b.ty(1.38):.1f}" text-anchor="end" font-size="6.4" font-weight="700" fill="#065F46">CO₂ p = 0.024</text>')

    # --- Panel c: Important Note Escalation (`S0b` to `S3: H-EB-MoE`) ---
    df_es = pd.read_csv(Q3_TAB / "q3_important_note_fusion_escalation.csv")
    df_s = df_es[~df_es["Fusion_Stage"].astype(str).str.startswith("S0a")].reset_index(drop=True)
    s_lbls = ["S0b: Single", "S1a: Stack-W", "S2a: Stack-G", "S1b: Whole", "S2b: Group", "S3: H-EB-MoE"]
    ns = len(s_lbls)
    ax_c = SVGAxes(234, 140, (0.0, 1.08), (-0.55, ns - 0.45), margin=(58, 8, 23, 4))
    ys_pos = [ns - 1 - i for i in range(ns)]
    ax_c.draw_grid_and_axes(
        [0.2, 0.5, 0.8],
        ys_pos,
        ytick_labels=s_lbls,
        xlabel="CO₂ safety floor (min) → mean R̄²",
        grid_y=False,
    )
    ax_c.defs.append(
        '<marker id="arrNeg" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.8" markerHeight="4.8" orient="auto">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{PAL["crimson"]}"/></marker>'
    )
    ax_c.hband(-0.44, 0.44, PAL["vermilion"], 0.10)
    for i in range(ns):
        yp = ys_pos[i]
        m_co2 = float(df_s.loc[i, "Mean_CO2_R2"])
        raw_min = float(df_s.loc[i, "Min_CO2_R2"])
        mn_co2 = max(0.02, raw_min)
        m_co = float(df_s.loc[i, "Mean_CO_R2"])
        py = ax_c.ty(yp)
        if raw_min < 0.0:
            ax_c.els.append(
                f'<line x1="{ax_c.tx(m_co2):.1f}" y1="{py:.1f}" x2="{ax_c.tx(0.015):.1f}" y2="{py:.1f}" '
                f'stroke="{PAL["crimson"]}" stroke-width="1.5" stroke-dasharray="2.5,1.8" marker-end="url(#arrNeg)"/>'
            )
            ax_c.els.append(
                f'<text x="{ax_c.tx(0.03):.1f}" y="{py - 3.6:.1f}" font-size="6.3" font-weight="700" fill="{PAL["crimson"]}">'
                f'min {raw_min:.2f}</text>'
            )
        else:
            ax_c.els.append(
                f'<line x1="{ax_c.tx(mn_co2):.1f}" y1="{py:.1f}" x2="{ax_c.tx(m_co2):.1f}" y2="{py:.1f}" '
                f'stroke="#94A3B8" stroke-width="2.2" stroke-linecap="round"/>'
            )
            ax_c.scatter([mn_co2], [yp], PAL["amber"], r=2.3, marker="square")
        col_d = PAL["vermilion"] if i == ns - 1 else PAL["teal"]
        ax_c.scatter([m_co2], [yp], col_d, r=2.9)
        ax_c.scatter([m_co], [yp], PAL["sapphire"], r=2.6, marker="diamond")
        fw = "700" if i == ns - 1 else "400"
        ax_c.els.append(
            f'<text x="{ax_c.tx(m_co) + 4.0:.1f}" y="{py + 2.5:.1f}" font-size="6.5" font-weight="{fw}" fill="#0F172A">'
            f'{m_co2:.3f} / {m_co:.3f}</text>'
        )

    html = f"""
    <div style="padding:3px 5px; display:grid; grid-template-columns:0.98fr 0.94fr 1.12fr; gap:6px; height:100%;">
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">a</span><span class="p-ttl">10×10 transfer R² (S0b)</span></div>
        <div class="leg-row" style="font-size:5.9pt;">
          <span style="color:{PAL['sapphire']}; font-weight:700;">□ 6B block</span>
          <span style="color:{PAL['vermilion']}; font-weight:700;">□ 6C block</span>
        </div>
        {svg_a}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">b</span><span class="p-ttl">Base-learner audit</span></div>
        <div class="leg-row" style="font-size:5.9pt;">
          <span style="color:{PAL['sapphire']};">● CO R̄²</span>
          <span style="color:{PAL['teal']};">◆ CO₂ R̄²</span>
        </div>
        {ax_b.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">c</span><span class="p-ttl">Whole vs. group EB shrinkage</span></div>
        <div class="leg-row" style="font-size:5.85pt; gap:5px;">
          <span style="color:#B45309;">■ Min CO₂</span>
          <span style="color:{PAL['teal']};">● Mean CO₂</span>
          <span style="color:{PAL['sapphire']};">◆ Mean CO</span>
        </div>
        {ax_c.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "fig_q3_03_important_note_matrix_and_moe", width_in=6.75, height_in=2.52, png_dpi=420)


def build_q3_04_all10_predictions(js: dict) -> None:
    df_p = pd.read_csv(Q3_TAB / "q3_all10_loho_performance.csv").set_index("Tag")
    panels = []

    for idx, (tag, let, short, hid, grp) in enumerate(TAGS_10):
        tr = js["trajectories"][tag]
        row = df_p.loc[tag]
        tp = np.array(tr["t_pri"], dtype=np.float64)
        y_co = np.array(tr["y_co_aligned"], dtype=np.float64)
        p_co = np.array(tr["pred_co"], dtype=np.float64)
        s_co = np.array(tr["std_co"], dtype=np.float64)
        y_co2 = np.array(tr["y_co2_aligned"], dtype=np.float64)
        p_co2 = np.array(tr["pred_co2"], dtype=np.float64)
        s_co2 = np.array(tr["std_co2"], dtype=np.float64)

        lead_s = float(row["Blind_Lead_Window_s"])
        t_end = float(tp[-1])
        ymax = max(65.0, float(np.nanmax(y_co)) * 1.15)

        h_sv = 98 if idx >= 8 else 90
        mb_sv = 24 if idx >= 8 else 16
        ax = SVGAxes(312, h_sv, (0.0, t_end), (0.0, ymax), margin=(28, 6, mb_sv, 3))
        cid = ax.add_clip(f"cq3_4_{idx}")
        # Shaded pre-shutoff blind-window lead zone
        ax.vband(t_end - lead_s, t_end, PAL["amber"], 0.20, cid)
        ax.draw_grid_and_axes(
            [0, 200, 400, 600, int(round(t_end, -1))],
            [0, 30, 60],
            xlabel="Physical time, t_phys (s)" if idx >= 8 else "",
            ylabel="m³/s" if idx % 2 == 0 else "",
        )
        # Subsample every 3 frames for ultra-clean vector PDF size + razor sharpness
        sl = slice(None, None, 3)
        lo_co = np.maximum(0.0, p_co[sl] - 1.96 * s_co[sl])
        hi_co = np.minimum(ymax * 0.98, p_co[sl] + 1.96 * s_co[sl])
        lo_co2 = np.maximum(0.0, p_co2[sl] - 1.96 * s_co2[sl])
        hi_co2 = p_co2[sl] + 1.96 * s_co2[sl]

        ax.ribbon(tp[sl], lo_co, hi_co, PAL["sapphire"], 0.15, cid)
        ax.ribbon(tp[sl], lo_co2, hi_co2, PAL["teal"], 0.16, cid)
        ax.polyline(tp[sl], y_co[sl], "#1E293B", sw=0.85, dash="2.2,1.6", opacity=0.82, clip_id=cid)
        ax.polyline(tp[sl], p_co[sl], PAL["sapphire"], sw=1.30, clip_id=cid)
        ax.polyline(tp[sl], y_co2[sl], "#475569", sw=0.80, dash="2,1.5", opacity=0.78, clip_id=cid)
        ax.polyline(tp[sl], p_co2[sl], PAL["teal"], sw=1.20, clip_id=cid)

        gcol = PAL["sapphire"] if grp == "6B" else PAL["vermilion"]
        panels.append(f"""
        <div class="panel">
          <div class="panel-hdr" style="margin-bottom:1px;">
            <span class="p-let" style="font-size:9.2pt;">{let}</span>
            <span class="p-ttl" style="font-size:7.1pt; color:{gcol};">{short} ({hid})</span>
            <span class="p-sub" style="font-size:6.1pt; color:#334155;">
              R²: <b style="color:{PAL['sapphire']};">CO {row['CO_R2']:.3f}</b> |
              <b style="color:#065F46;">CO₂ {row['CO2_R2']:.3f}</b> · Lead {lead_s:.1f}s
            </span>
          </div>
          {ax.to_svg()}
        </div>
        """)

    html = f"""
    <div style="padding:3px 5px; display:flex; flex-direction:column; height:100%; gap:2px;">
      <div class="leg-row" style="justify-content:space-between; font-size:6.2pt; border-bottom:0.7px solid #E2E8F0; padding-bottom:2px;">
        <span><b>Strict 10-Fold Nested LOHO</b> (0% probe duty · R̄²<sub>CO</sub> = 0.866, R̄²<sub>CO₂</sub> = 0.726, R̄²<sub>C<sub>tot</sub></sub> = 0.905)</span>
        <span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span><b>Pred CO (95% CI)</b></span> &nbsp;
          <span class="leg-item"><span class="sw-line" style="color:{PAL['teal']};"></span><b>Pred CO₂</b></span> &nbsp;
          <span class="leg-item"><span class="sw-dash" style="color:#1E293B;"></span>Aligned truth</span> &nbsp;
          <span class="leg-item"><span class="sw-box" style="background:#FDE68A;"></span>36.7 s lead window</span>
        </span>
      </div>
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:3px 9px; flex:1;">
        {''.join(panels)}
      </div>
    </div>
    """
    render_html_figure(html, "fig_q3_04_all10_realtime_predictions", width_in=6.75, height_in=6.30, png_dpi=380)


def build_q3_05_hard_heats(js: dict) -> None:
    # --- Panel a: Att06 10x Dust-Fouling Resilience ---
    tr6 = js["trajectories"]["Att06_6C02058"]
    t6 = np.array(tr6["t_pri"], dtype=np.float64)[::3]
    ax_a = SVGAxes(206, 134, (0, 688), (0, 62), margin=(30, 6, 23, 4))
    ca = ax_a.add_clip("cq3_5a")
    ax_a.vband(420.0, 540.0, PAL["amber"], 0.16, ca)
    ax_a.draw_grid_and_axes([0, 200, 400, 650], [0, 20, 40, 60], xlabel="Physical time on Att06, t (s)", ylabel="Flow (m³/s)")
    ax_a.polyline(t6, np.array(tr6["y_co_aligned"], dtype=np.float64)[::3], "#1E293B", sw=0.9, dash="2,1.5", clip_id=ca)
    ax_a.polyline(t6, np.array(tr6["pred_co"], dtype=np.float64)[::3], PAL["sapphire"], sw=1.35, clip_id=ca)
    ax_a.polyline(t6, np.array(tr6["y_co2_aligned"], dtype=np.float64)[::3], "#64748B", sw=0.85, dash="2,1.5", clip_id=ca)
    ax_a.polyline(t6, np.array(tr6["pred_co2"], dtype=np.float64)[::3], PAL["teal"], sw=1.30, clip_id=ca)
    ax_a.els.append(
        f'<text x="{ax_a.tx(18):.1f}" y="{ax_a.ty(56):.1f}" text-anchor="start" font-size="6.5" font-weight="700" fill="#065F46">'
        f'CO R² = 0.924 · CO₂ R² = 0.881</text>'
    )
    ax_a.els.append(
        f'<text x="{ax_a.tx(480):.1f}" y="{ax_a.ty(56):.1f}" text-anchor="middle" font-size="6.1" font-weight="700" fill="#9A3412">'
        f'10× dust zone</text>'
    )

    # --- Panel b: Att05 48.7% Packet-Drop Rescue (Stopwatch -0.55 vs 61-D +0.937 & 73-D +0.909) ---
    tr5 = js["trajectories"]["Att05_6C02057"]
    nm5 = js["att05_nom_pred"]
    t5 = np.array(tr5["t_pri"], dtype=np.float64)
    ev5 = np.array(tr5["eval_mask"], dtype=bool)
    y5 = np.array(tr5["y_co_aligned"], dtype=np.float64)
    p5_73 = np.array(tr5["pred_co"], dtype=np.float64)
    p5_61 = np.array(nm5["pred_co_61d_nom"], dtype=np.float64)
    p5_sw = np.array(nm5["pred_co_rowclock_nom"], dtype=np.float64)

    t_cen5 = float(t5[np.where(ev5)[0][-1]])
    ax_b = SVGAxes(206, 134, (0, 718), (0, 58), margin=(28, 6, 23, 4))
    cb = ax_b.add_clip("cq3_5b")
    ax_b.vband(t_cen5, float(t5[-1]), PAL["amber"], 0.14, cb)
    ax_b.draw_grid_and_axes([0, 250, 500, 710], [0, 25, 50], xlabel="Physical time on Att05, t (s)", ylabel="CO (m³/s)")
    ax_b.polyline(t5[ev5][::2], p5_sw[::2], "#94A3B8", sw=1.05, dash="3,2", clip_id=cb)
    ax_b.polyline(t5[ev5][::2], y5[ev5][::2], "#0F172A", sw=0.95, dash="2,1.5", clip_id=cb)
    ax_b.polyline(t5[::2], p5_61[::2], PAL["sapphire"], sw=1.30, clip_id=cb)
    ax_b.polyline(t5[::2], p5_73[::2], PAL["vermilion"], sw=1.25, dash="4,1.8", clip_id=cb)
    ax_b.els.append(
        f'<text x="{ax_b.tx(340):.1f}" y="{ax_b.ty(52.5):.1f}" text-anchor="middle" font-size="6.5" font-weight="700" fill="{PAL["sapphire"]}">'
        f'61-D O₂-free: +0.937 (vs. −0.55 clock)</text>'
    )

    # --- Panel c: Att07 Dual-Segment Tracking Across Turndown Break (//) & Reblow ---
    tr7 = js["trajectories"]["Att07_6C02059"]
    rb7 = tr7["reblow"]
    t7_p = np.array(tr7["t_pri"], dtype=np.float64)[::3]
    t7_r = 760.0 + np.array(rb7["t_reb"], dtype=np.float64) * 1.6  # broken axis after 717 s

    ax_c = SVGAxes(206, 134, (0, 860), (0, 62), margin=(28, 6, 23, 4))
    cc = ax_c.add_clip("cq3_5c")
    ax_c.defs.append(
        '<marker id="arrRb7" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.8" markerHeight="4.8" orient="auto">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{PAL["vermilion"]}"/></marker>'
    )
    ax_c.vband(720, 756, "#F1F5F9", 0.95, cc)
    ax_c.draw_grid_and_axes(
        [0, 350, 700, 840],
        [0, 25, 50],
        xtick_labels=["0", "350", "700", "55*"],
        xlabel="Primary (s) // Reblow* (s)",
        ylabel="Flow (m³/s)",
    )
    ax_c.polyline(t7_p, np.array(tr7["y_co_aligned"], dtype=np.float64)[::3], "#1E293B", sw=0.85, dash="2,1.5", clip_id=cc)
    ax_c.polyline(t7_p, np.array(tr7["pred_co"], dtype=np.float64)[::3], PAL["sapphire"], sw=1.30, clip_id=cc)
    ax_c.polyline(t7_p, np.array(tr7["pred_co2"], dtype=np.float64)[::3], PAL["teal"], sw=1.20, clip_id=cc)
    # Reblow segment (true CO ~ 0.42 m3/s, gated pred ~ 0.39 m3/s)
    ax_c.polyline(t7_r, np.array(rb7["y_co_reb"], dtype=np.float64), "#1E293B", sw=1.0, dash="2,1.5", clip_id=cc)
    ax_c.polyline(t7_r, np.array(rb7["pred_co_reb"], dtype=np.float64), PAL["vermilion"], sw=1.65, clip_id=cc)
    bx, by = ax_c.tx(738), ax_c.mt + ax_c.ph
    ax_c.els.append(f'<line x1="{bx - 3:.1f}" y1="{by + 3:.1f}" x2="{bx + 1:.1f}" y2="{by - 3:.1f}" stroke="#0F172A" stroke-width="0.9"/>')
    ax_c.els.append(f'<line x1="{bx + 1:.1f}" y1="{by + 3:.1f}" x2="{bx + 5:.1f}" y2="{by - 3:.1f}" stroke="#0F172A" stroke-width="0.9"/>')
    ax_c.els.append(
        f'<text x="{ax_c.tx(335):.1f}" y="{ax_c.ty(55.5):.1f}" text-anchor="middle" font-size="6.6" font-weight="700" fill="#0F172A">'
        f'Full-seg R² = 0.965 · Vol +2.9%</text>'
    )
    # Crisp callout explaining near-zero low-carbon reblow suppressed by flameout gate
    ax_c.els.append(
        f'<line x1="{ax_c.tx(808):.1f}" y1="{ax_c.ty(21.5):.1f}" x2="{ax_c.tx(808):.1f}" y2="{ax_c.ty(2.5):.1f}" '
        f'stroke="{PAL["vermilion"]}" stroke-width="0.95" marker-end="url(#arrRb7)"/>'
    )
    ax_c.els.append(
        f'<text x="{ax_c.tx(854):.1f}" y="{ax_c.ty(29.0):.1f}" text-anchor="end" font-size="5.8" font-weight="700" fill="#9A3412">'
        f'Low-C reblow</text>'
    )
    ax_c.els.append(
        f'<text x="{ax_c.tx(854):.1f}" y="{ax_c.ty(23.5):.1f}" text-anchor="end" font-size="5.6" fill="#475569">'
        f'~0.4 m³/s (gated)</text>'
    )

    html = f"""
    <div style="padding:3px 5px; display:grid; grid-template-columns:1fr 1fr 1fr; gap:7px; height:100%;">
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">a</span><span class="p-ttl">Att06 10× fouling resilience</span></div>
        <div class="leg-row" style="font-size:5.95pt; gap:5px;">
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span>Pred CO</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['teal']};"></span>Pred CO₂</span>
          <span class="leg-item"><span class="sw-dash" style="color:#1E293B;"></span>Truth</span>
        </div>
        {ax_a.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">b</span><span class="p-ttl">Att05 48.7% drop rescue</span></div>
        <div class="leg-row" style="font-size:5.95pt; gap:4px;">
          <span class="leg-item"><span class="sw-dash" style="color:#94A3B8;"></span>Clock</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span><b>61-D</b></span>
          <span class="leg-item"><span class="sw-dash" style="color:{PAL['vermilion']};"></span><b>73-D</b></span>
        </div>
        {ax_b.to_svg()}
      </div>
      <div class="panel">
        <div class="panel-hdr"><span class="p-let">c</span><span class="p-ttl">Att07 broken-axis reblow</span></div>
        <div class="leg-row" style="font-size:5.95pt; gap:5px;">
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span>Primary</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']};"></span><b>Reblow* (s=1)</b></span>
        </div>
        {ax_c.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "fig_q3_05_hard_heats_and_reblow_diagnostics", width_in=6.75, height_in=2.38, png_dpi=420)


def build_q3_06_probe_pareto(js: dict) -> None:
    df_pr = pd.read_csv(Q3_TAB / "q3_probe_lifespan_pareto.csv")
    duty = df_pr["Probe_Duty_Cycle_Pct"].to_numpy()
    r_co = df_pr["Mean_CO_R2"].to_numpy()
    r_co2 = df_pr["Mean_CO2_R2"].to_numpy()

    # --- Panel a: Probe Duty-Cycle vs Service-Life Pareto Frontier ---
    ax_a = SVGAxes(308, 138, (-0.8, 17.5), (0.70, 0.935), margin=(36, 10, 23, 4))
    ca = ax_a.add_clip("cq3_6a")
    ax_a.vband(4.6, 6.4, PAL["vermilion"], 0.11, ca)
    ax_a.draw_grid_and_axes([0, 4, 8, 12, 16], [0.72, 0.78, 0.84, 0.90], xlabel="Raman probe duty cycle (% of blow)", ylabel="10-fold LOHO mean R̄²")
    ax_a.polyline(duty, r_co, PAL["sapphire"], sw=1.55, clip_id=ca)
    ax_a.polyline(duty, r_co2, PAL["teal"], sw=1.55, clip_id=ca)
    ax_a.scatter(duty, r_co, PAL["sapphire"], r=3.0)
    ax_a.scatter(duty, r_co2, PAL["teal"], r=2.9, marker="diamond")
    # Highlight 5.51% sweet spot (index 2)
    ax_a.scatter([duty[2]], [r_co[2]], PAL["vermilion"], r=4.2)
    ax_a.scatter([duty[2]], [r_co2[2]], PAL["vermilion"], r=4.0, marker="diamond")

    mult_lbls = ["Zero wear", "26.3×", "★ 18.2× Sweet Spot", "12.0×", "6.2×"]
    offsets_y = [-8, -8, -10, 11, -8]
    for i, (dx, ry, mlb, dy_o) in enumerate(zip(duty, r_co, mult_lbls, offsets_y)):
        fw = "700" if i == 2 else "400"
        col = "#9A3412" if i == 2 else "#334155"
        anc = "start" if i == 0 else ("end" if i == 4 else "middle")
        ax_a.els.append(
            f'<text x="{ax_a.tx(dx):.1f}" y="{ax_a.ty(ry) + dy_o:.1f}" text-anchor="{anc}" '
            f'font-size="6.8" font-weight="{fw}" fill="{col}">{mlb}</text>'
        )

    # --- Panel b: Att01 Delayed-Arrival (t_p + 10 s) Micro-Pulse Calibration Demo ---
    dm = js["att01_probe_calibration_demo"]
    t_d = np.array(dm["t"], dtype=np.float64)
    y_t = np.array(dm["y_co_true"], dtype=np.float64)
    p_0 = np.array(dm["pred_co_0pct"], dtype=np.float64)
    p_5 = np.array(dm["pred_co_5pct"], dtype=np.float64)
    t_up = [float(x) for x in dm["probe_update_times_s"]]

    ax_b = SVGAxes(316, 138, (0, 710), (0, 64), margin=(30, 8, 23, 4))
    cb = ax_b.add_clip("cq3_6b")
    # Shade each 10 s Raman pulse [t_upd - 10, t_upd] and vertical causal update line at t_upd
    for tu in t_up:
        ax_b.vband(tu - 10.0, tu, PAL["teal"], 0.20, cb)
        ax_b.vline(tu, PAL["teal"], sw=0.85, dash="2.5,2")
    ax_b.draw_grid_and_axes([0, 210, 360, 510, 660], [0, 20, 40, 60], xlabel="Physical time on Att01, t_phys (s)", ylabel="CO flow (m³/s)")
    ax_b.polyline(t_d[::3], y_t[::3], "#0F172A", sw=0.95, dash="2.2,1.6", opacity=0.85, clip_id=cb)
    ax_b.polyline(t_d[::3], p_0[::3], PAL["sapphire"], sw=1.15, dash="3.5,2", opacity=0.85, clip_id=cb)
    ax_b.polyline(t_d[::3], p_5[::3], PAL["vermilion"], sw=1.50, clip_id=cb)

    ax_b.els.append(
        f'<rect x="{ax_b.tx(12):.1f}" y="{ax_b.ty(62.5):.1f}" width="102" height="16" rx="2.5" '
        f'fill="#FFF7ED" stroke="{PAL["vermilion"]}" stroke-width="0.65"/>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(12) + 51:.1f}" y="{ax_b.ty(62.5) + 10.8:.1f}" text-anchor="middle" '
        f'font-size="6.6" font-weight="700" fill="#9A3412">R²: 0.616 → 0.725 (4 pulses)</text>'
    )

    html = f"""
    <div style="padding:3px 6px; display:grid; grid-template-columns:0.98fr 1.02fr; gap:10px; height:100%;">
      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">a</span>
          <span class="p-ttl">Probe duty-cycle vs. lifespan Pareto</span>
          <span class="p-sub">94.5% wear cut</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span><b>Mean CO R̄² (0.900)</b></span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['teal']};"></span><b>Mean CO₂ R̄² (0.795)</b></span>
        </div>
        {ax_a.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">b</span>
          <span class="p-ttl">Delayed-arrival (t<sub>p</sub> + 10 s) Kalman calibration</span>
          <span class="p-sub">Att01 · 5.51% duty</span>
        </div>
        <div class="leg-row" style="gap:6px;">
          <span class="leg-item"><span class="sw-box" style="background:#A7F3D0;"></span>10 s Raman pulse</span>
          <span class="leg-item"><span class="sw-dash" style="color:{PAL['sapphire']};"></span>0% duty</span>
          <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']}; border-top-width:2px;"></span><b>5.51% duty</b></span>
        </div>
        {ax_b.to_svg()}
      </div>
    </div>
    """
    render_html_figure(html, "fig_q3_06_probe_lifespan_pareto", width_in=6.75, height_in=2.45, png_dpi=420)


if __name__ == "__main__":
    js_data = json.loads((Q3_DIR / "q3_summary_metrics.json").read_text(encoding="utf-8"))
    build_q3_01_complementarity(js_data)
    build_q3_02_sobolev(js_data)
    build_q3_03_important_note()
    build_q3_04_all10_predictions(js_data)
    build_q3_05_hard_heats(js_data)
    build_q3_06_probe_pareto(js_data)
