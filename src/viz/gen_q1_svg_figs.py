# -*- coding: utf-8 -*-
"""
Generate Problem 1 Infinite-Resolution Vector PDF + High-DPI PNG Figures via `svg_pdf_engine`:
  1. q1_four_anomaly_slices.pdf (.png)  [3.60 x 2.86 in]
  2. q1_whitening_scree.pdf (.png)      [3.05 x 2.86 in]
  3. q1_blind_benchmark.pdf (.png)      [6.75 x 3.40 in]
  4. q1_all10_surfaces.pdf (.png)       [4.45 x 2.65 in, Hybrid Vector+3D Mesh PDF]
  5. Att05_6C02057_surface.pdf (.png)   [2.22 x 2.65 in, Hybrid Vector+3D Mesh PDF]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.svg_pdf_engine import PAL, SVGAxes, png_to_data_uri, render_html_figure


def _extract_box_curves(img_rgb: np.ndarray, x0: int, x1: int, y0: int, y1: int):
    sub = img_rgb[y0:y1 + 1, x0:x1 + 1].astype(np.float64)
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    mask_gold = (r > 195) & (g > 135) & (b < 115) & ((r - b) > 95)
    mask_purp = (b > 55) & (g < 110) & ((b - g) > 25) & (r > 35) & (r < 175)
    h, w = r.shape
    xs = np.arange(w, dtype=np.float64) / max(w - 1, 1)

    def trace_mask(msk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vx, vy = [], []
        for cx in range(w):
            ys = np.where(msk[:, cx])[0]
            if len(ys) > 0:
                vx.append(xs[cx])
                vy.append(1.0 - float(np.median(ys)) / max(h - 1, 1))
        return np.array(vx), np.array(vy)

    return trace_mask(mask_purp), trace_mask(mask_gold)


def build_q1_slices_and_scree() -> None:
    # --- 1. q1_four_anomaly_slices.pdf (3.60 x 2.86 in) ---
    src_sl = np.array(Image.open(ROOT / "results" / "q1_v22" / "figures" / "q1_four_anomaly_slices.png").convert("RGB"))
    boxes = [
        (265, 1666, 179, 939),
        (1949, 3349, 179, 939),
        (265, 1666, 1163, 1923),
        (1949, 3349, 1163, 1923),
    ]
    panel_meta = [
        ("a", "Dust blackout", "Att05 · 73.6 s", (308.0, 1055.0), (-2300.0, 52400.0), (0.635, 0.995, 0.80, 0.995),
         (330.0, 1030.0), (0.0, 54.0), [400, 600, 800, 1000], [0, 25, 50]),
        ("b", "UV hot pixel", "Att06 · 220.8 s", (374.3, 392.2), (565.0, 2625.0), (0.56, 0.995, 0.78, 0.995),
         (375.0, 391.5), (0.55, 2.65), [376, 380, 384, 388, 391], [0.8, 1.6, 2.4]),
        ("c", "Cosmic spike", "Att07 · 189.0 s", (448.6, 466.2), (460.0, 5740.0), (0.56, 0.995, 0.78, 0.995),
         (449.5, 465.5), (0.45, 5.80), [450, 454, 458, 462, 465], [1, 3, 5]),
        ("d", "Spark flash", "Att09 · 594.0 s", (308.0, 1055.0), (-3100.0, 68800.0), (0.01, 0.39, 0.78, 0.995),
         (330.0, 1030.0), (0.0, 70.0), [400, 600, 800, 1000], [0, 30, 65]),
    ]

    panels_html = []
    for idx, ((x0, x1, y0, y1), (let, ttl, sub, xlim_o, ylim_o, lmask, xlim_p, ylim_p, xt, yt)) in enumerate(
        zip(boxes, panel_meta)
    ):
        box_img = src_sl.copy()
        bh, bw = y1 - y0 + 1, x1 - x0 + 1
        lx0, lx1 = x0 + int(lmask[0] * bw), x0 + int(lmask[1] * bw)
        ly0, ly1 = y0 + int((1.0 - lmask[3]) * bh), y0 + int((1.0 - lmask[2]) * bh)
        box_img[ly0:ly1, lx0:lx1] = 255
        if idx in (0, 3):
            box_img[y0 + int(0.75 * bh): y0 + int(0.92 * bh), x0 + int(0.11 * bw): x0 + int(0.39 * bw)] = 255

        (px_r, py_r), (px_g, py_g) = _extract_box_curves(box_img, x0, x1, y0, y1)
        wl_r = xlim_o[0] + px_r * (xlim_o[1] - xlim_o[0])
        val_r = np.maximum(ylim_o[0] + py_r * (ylim_o[1] - ylim_o[0]), 0.0) / 1000.0
        wl_g = xlim_o[0] + px_g * (xlim_o[1] - xlim_o[0])
        val_g = np.maximum(ylim_o[0] + py_g * (ylim_o[1] - ylim_o[0]), 0.0) / 1000.0

        # Subsample dense curves slightly (every 2 px) for compact crisp SVG paths
        if len(wl_r) > 350:
            wl_r, val_r = wl_r[::2], val_r[::2]
        if len(wl_g) > 350:
            wl_g, val_g = wl_g[::2], val_g[::2]

        ax = SVGAxes(164, 102, xlim_p, ylim_p, margin=(29, 6, 22, 4))
        cid = ax.add_clip(f"c_sl_{idx}")
        ax.draw_grid_and_axes(
            xt,
            yt,
            xlabel="Wavelength (nm)" if idx >= 2 else "",
            ylabel="Counts (×10³)" if idx % 2 == 0 else "",
        )
        if idx == 1:
            ax.vband(382.6, 384.0, PAL["amber"], 0.20, cid)
            ax.els.append(
                f'<text x="{ax.tx(384.4):.1f}" y="{ax.ty(2.35):.1f}" font-size="7.2" fill="#9A3412">383.3 nm hot col</text>'
            )
        elif idx == 2:
            ax.vband(456.8, 458.0, PAL["amber"], 0.20, cid)
            ax.els.append(
                f'<text x="{ax.tx(458.3):.1f}" y="{ax.ty(5.05):.1f}" font-size="7.2" fill="#9A3412">Charge spike</text>'
            )
        elif idx == 3:
            ax.hline(65.535, PAL["slate"], sw=0.8, dash="2.5,2")
            ax.els.append(
                f'<text x="{ax.tx(350):.1f}" y="{ax.ty(60.5):.1f}" font-size="7.0" fill="#475569">16-bit ceiling (65.5k)</text>'
            )

        ax.polyline(wl_r, val_r, "#475569", sw=0.95, opacity=0.92, clip_id=cid)
        ax.polyline(wl_g, val_g, PAL["vermilion"], sw=1.25, clip_id=cid, halo=True)

        panels_html.append(f"""
        <div class="panel">
          <div class="panel-hdr">
            <span class="p-let">{let}</span>
            <span class="p-ttl">{ttl}</span>
            <span class="p-sub">{sub}</span>
          </div>
          {ax.to_svg()}
        </div>
        """)

    sl_html = f"""
    <div style="padding:3px 5px; display:flex; flex-direction:column; height:100%;">
      <div class="leg-row" style="justify-content:flex-end; margin-bottom:3px;">
        <span class="leg-item"><span class="sw-line" style="color:#475569;"></span>Raw observed spectrum</span>
        <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']}; border-top-width:2.2px;"></span><b>WLR-PCHIP-FBS</b> restored</span>
      </div>
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px 7px; flex:1;">
        {''.join(panels_html)}
      </div>
    </div>
    """
    render_html_figure(sl_html, "q1_four_anomaly_slices", width_in=3.60, height_in=2.86, png_dpi=450)

    # --- 2. q1_whitening_scree.pdf (3.05 x 2.86 in, exact height match!) ---
    src_sc = np.array(Image.open(ROOT / "results" / "q1_v22" / "figures" / "q1_whitening_scree.png").convert("RGB"))
    sub_sc = src_sc[106:1266, 231:2316].astype(np.float64)
    sub_sc[0:335, 1040:] = 255.0
    sub_sc[220:330, 165:355] = 255.0
    sub_sc[810:925, 995:1205] = 255.0
    sub_sc[:, 148:165] = 255.0
    sub_sc[:, 1024:1041] = 255.0

    r_s, g_s, b_s = sub_sc[:, :, 0], sub_sc[:, :, 1], sub_sc[:, :, 2]
    mask_gold = (r_s > 195) & (g_s > 135) & (b_s < 115) & ((r_s - b_s) > 95)
    mask_purp = (b_s > 55) & (g_s < 95) & ((b_s - g_s) > 28) & (r_s > 40) & (r_s < 160)

    h_sc, w_sc = r_s.shape
    y_dot_gold = int(np.argmax(mask_gold[950:1150, 400:1800].sum(axis=1))) + 950
    y_dot_purp = int(np.argmax(mask_purp[1020:1180, 100:950].sum(axis=1))) + 1020
    mask_gold[y_dot_gold - 5: y_dot_gold + 6, 220:] = False
    mask_gold[y_dot_gold - 5: y_dot_gold + 6, :135] = False
    mask_purp[y_dot_purp - 5: y_dot_purp + 6, :990] = False
    mask_purp[y_dot_purp - 5: y_dot_purp + 6, 1075:] = False

    def _trace_scree(msk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ks, ys_n = [1.0], [1.0]
        for cx in range(12, w_sc):
            yy = np.where(msk[:, cx])[0]
            if len(yy) >= 2:
                ks.append(200.0 * cx / max(w_sc - 1, 1))
                ys_n.append(1.0 - float(np.median(yy)) / max(h_sc - 1, 1))
        return np.array(ks), np.array(ys_n)

    k_w_raw, yn_w = _trace_scree(mask_gold)
    k_u_raw, yn_u = _trace_scree(mask_purp)
    log_top, log_bot = math.log10(1.48), math.log10(6.4e-4)
    sv_w_raw = 10.0 ** (log_bot + yn_w * (log_top - log_bot))
    sv_u_raw = 10.0 ** (log_bot + yn_u * (log_top - log_bot))
    sv_w_raw[0] = sv_u_raw[0] = 1.0

    k_grid = np.arange(1, 201, dtype=np.float64)
    w_curve = np.minimum.accumulate(np.interp(k_grid, k_w_raw, sv_w_raw))
    u_curve = np.minimum.accumulate(np.interp(k_grid, k_u_raw, sv_u_raw))
    w_curve[0] = u_curve[0] = 1.0
    tau_u = float(u_curve[98])
    tau_w = float(w_curve[14])

    ax_s = SVGAxes(282, 225, (0.0, 200.0), (6.2e-4, 1.50), margin=(40, 8, 25, 5), yscale="log")
    cid_s = ax_s.add_clip("c_scree")
    ax_s.vband(28.0, 200.0, "#F1F5F9", 0.85, cid_s)
    ax_s.draw_grid_and_axes(
        [0, 50, 100, 150, 200],
        [1e-3, 1e-2, 1e-1, 1.0],
        ytick_labels=["10⁻³", "10⁻²", "10⁻¹", "10⁰"],
        xlabel="Singular-value index, <tspan font-style='italic'>k</tspan>",
        ylabel="Normalized singular value, <tspan font-style='italic'>σ</tspan><tspan font-size='6.2' dy='1.8'>k</tspan><tspan dy='-1.8'> / </tspan><tspan font-style='italic'>σ</tspan><tspan font-size='6.2' dy='1.8'>1</tspan><tspan dy='-1.8'></tspan>",
    )
    ax_s.hline(tau_u, PAL["sapphire"], sw=0.85, dash="2,2", opacity=0.85)
    ax_s.hline(tau_w, PAL["vermilion"], sw=0.95, dash="2,2", opacity=0.90)
    ax_s.vline(99.0, PAL["sapphire"], sw=1.0, dash="4,2.5", opacity=0.90)
    ax_s.vline(15.0, PAL["vermilion"], sw=1.1, dash="4,2.5", opacity=0.95)

    ax_s.polyline(k_grid, u_curve, PAL["sapphire"], sw=1.45, clip_id=cid_s)
    ax_s.polyline(k_grid, w_curve, PAL["vermilion"], sw=1.65, clip_id=cid_s, halo=True)
    ax_s.scatter([15.0], [tau_w], PAL["vermilion"], r=3.1)
    ax_s.scatter([99.0], [tau_u], PAL["sapphire"], r=2.9)

    # Rank collapse arrow & crisp labels
    ax_s.defs.append(
        '<marker id="arrSc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">'
        '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0F172A"/></marker>'
    )
    ya = ax_s.ty(0.045)
    ax_s.els.append(
        f'<line x1="{ax_s.tx(97.0):.1f}" y1="{ya:.1f}" x2="{ax_s.tx(17.5):.1f}" y2="{ya:.1f}" '
        f'stroke="#0F172A" stroke-width="1.15" marker-end="url(#arrSc)"/>'
    )
    ax_s.els.append(
        f'<rect x="{ax_s.tx(26):.1f}" y="{ya - 23:.1f}" width="{ax_s.tx(91) - ax_s.tx(26):.1f}" height="19" '
        f'rx="3" fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD5E1" stroke-width="0.65"/>'
    )
    ax_s.els.append(
        f'<text x="{ax_s.tx(58.5):.1f}" y="{ya - 10.5:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#0F172A">'
        f'Rank 99 → 15 (−85%)</text>'
    )
    ax_s.els.append(
        f'<text x="{ax_s.tx(18.5):.1f}" y="{ax_s.ty(0.24):.1f}" font-size="7.8" font-weight="700" fill="{PAL["vermilion"]}">K = 15</text>'
    )
    ax_s.els.append(
        f'<text x="{ax_s.tx(103.0):.1f}" y="{ax_s.ty(0.0038):.1f}" font-size="7.8" font-weight="700" fill="{PAL["sapphire"]}">K = 99</text>'
    )
    ax_s.els.append(
        f'<text x="{ax_s.tx(122.0):.1f}" y="{ax_s.ty(2.1e-3):.1f}" text-anchor="middle" font-size="7.4" fill="#64748B">'
        f'Marchenko–Pastur bulk noise floor</text>'
    )

    sc_html = f"""
    <div style="padding:3px 5px; display:flex; flex-direction:column; height:100%;">
      <div class="panel-hdr">
        <span class="p-let">e</span>
        <span class="p-ttl">Whitened Gavish–Donoho rank</span>
        <span class="p-sub">Att02 · 6B03206</span>
      </div>
      <div class="leg-row" style="margin-bottom:2px;">
        <span class="leg-item"><span class="sw-line" style="color:{PAL['sapphire']};"></span>Unwhitened (K = 99)</span>
        <span class="leg-item"><span class="sw-line" style="color:{PAL['vermilion']}; border-top-width:2.2px;"></span><b>Column-whitened (K = 15)</b></span>
      </div>
      {ax_s.to_svg()}
    </div>
    """
    render_html_figure(sc_html, "q1_whitening_scree", width_in=3.05, height_in=2.86, png_dpi=550)


def build_q1_blind_benchmark() -> None:
    run = ROOT / "results" / "q1_v22"
    semi_df = pd.read_csv(run / "q1_v22_blind_benchmark_comparison.csv")
    semi_df["Key"] = semi_df["Method"].str.split("_", n=1).str[0]
    semi_df = semi_df.set_index("Key")

    phys_df = pd.read_csv(run / "q1_v22_nonlowrank_physical_benchmark.csv")
    phys_df["Key"] = phys_df["Method"].str.split("_", n=1).str[0]
    phys_df = phys_df.set_index("Key")

    real_sum = pd.read_csv(run / "q1_v22_real_holdout_summary.csv")
    real_sum["Key"] = real_sum["Method"].str.split("_", n=1).str[0]
    real_sum = real_sum.set_index("Key")
    real_cv = pd.read_csv(run / "q1_v22_real_data_holdout_cv.csv")

    # --- Panel a: Tier-1 Semi-synthetic benchmark ---
    s_keys = ["M1", "M4", "M2", "M3", "M5", "M5b", "M6"]
    s_lbls = [
        "2D Median + SG (M1)",
        "2D Tensor B-Spline (M4)",
        "Hampel + SVD (M2)",
        "Unwhitened SVD (M3)",
        "CubicSpline SVD (M5)",
        "Shared-Mask Abl. (M5*)",
        "★ Ours: WLR-PCHIP (M6)",
    ]
    n_a = len(s_keys)
    ax_a = SVGAxes(312, 130, (12.0, 11000.0), (-0.55, n_a - 0.45), margin=(104, 10, 23, 4), xscale="log")
    # Invert y manually by mapping row i -> (n_a - 1 - i)
    y_pos_a = [n_a - 1 - i for i in range(n_a)]
    ax_a.draw_grid_and_axes(
        [20, 100, 1000, 5000],
        y_pos_a,
        xtick_labels=["20", "10²", "10³", "5×10³"],
        ytick_labels=s_lbls,
        xlabel="← Lower is better · RMSE on Att02 (ADC counts, log)",
        grid_y=False,
    )
    # Highlight M6 row
    ax_a.hband(-0.44, 0.44, PAL["vermilion"], 0.11)
    for i, k in enumerate(s_keys):
        yp = y_pos_a[i]
        vc = float(semi_df.loc[k, "Clean_Denoise_RMSE"])
        vg = float(semi_df.loc[k, "Global_RMSE"])
        yc, yg = yp + 0.15, yp - 0.15
        ax_a.els.append(
            f'<line x1="{ax_a.tx(12.0):.1f}" y1="{ax_a.ty(yc):.1f}" x2="{ax_a.tx(vc):.1f}" y2="{ax_a.ty(yc):.1f}" '
            f'stroke="{PAL["sapphire"]}" stroke-width="1.25"/>'
        )
        ax_a.scatter([vc], [yc], PAL["sapphire"], r=2.6)
        ax_a.els.append(
            f'<line x1="{ax_a.tx(12.0):.1f}" y1="{ax_a.ty(yg):.1f}" x2="{ax_a.tx(vg):.1f}" y2="{ax_a.ty(yg):.1f}" '
            f'stroke="{PAL["vermilion"]}" stroke-width="1.25"/>'
        )
        ax_a.scatter([vg], [yg], PAL["vermilion"], r=2.6, marker="diamond")
        fw = "700" if k == "M6" else "400"
        ax_a.els.append(
            f'<text x="{ax_a.tx(vc) + 4.5:.1f}" y="{ax_a.ty(yc) + 2.4:.1f}" font-size="7.1" font-weight="{fw}" fill="{PAL["sapphire"]}">{vc:.1f}</text>'
        )
        if k in ("M1", "M5", "M6"):
            ax_a.els.append(
                f'<text x="{ax_a.tx(vg) + 4.5:.1f}" y="{ax_a.ty(yg) + 2.6:.1f}" font-size="7.1" font-weight="{fw}" fill="{PAL["vermilion"]}">{vg:.0f}</text>'
            )

    # --- Panel b: Tier-2 Full-rank (rank=65) Planck benchmark ---
    p_keys = ["M1", "M4", "M2", "M3", "M5", "M6"]
    p_lbls = [
        "2D Median + SG (M1)",
        "2D Tensor B-Spline (M4)",
        "Hampel + SVD (M2)",
        "Unwhitened SVD (M3)",
        "CubicSpline SVD (M5)",
        "★ Ours: WLR-PCHIP (M6)",
    ]
    n_b = len(p_keys)
    ax_b = SVGAxes(312, 130, (20.0, 24000.0), (-0.55, n_b - 0.45), margin=(104, 10, 23, 4), xscale="log")
    y_pos_b = [n_b - 1 - i for i in range(n_b)]
    ax_b.draw_grid_and_axes(
        [30, 100, 1000, 10000],
        y_pos_b,
        xtick_labels=["30", "10²", "10³", "10⁴"],
        ytick_labels=p_lbls,
        xlabel="← Lower is better · RMSE on Planck flame truth (counts)",
        grid_y=False,
    )
    ax_b.hband(-0.44, 0.44, PAL["teal"], 0.11)
    for i, k in enumerate(p_keys):
        yp = y_pos_b[i]
        vg = float(phys_df.loc[k, "Global_RMSE"])
        va = float(phys_df.loc[k, "Anomaly_Repair_RMSE"])
        yg, ya = yp + 0.15, yp - 0.15
        ax_b.els.append(
            f'<line x1="{ax_b.tx(20.0):.1f}" y1="{ax_b.ty(yg):.1f}" x2="{ax_b.tx(vg):.1f}" y2="{ax_b.ty(yg):.1f}" '
            f'stroke="{PAL["teal"]}" stroke-width="1.3"/>'
        )
        ax_b.scatter([vg], [yg], PAL["teal"], r=2.6)
        ax_b.els.append(
            f'<line x1="{ax_b.tx(20.0):.1f}" y1="{ax_b.ty(ya):.1f}" x2="{ax_b.tx(va):.1f}" y2="{ax_b.ty(ya):.1f}" '
            f'stroke="{PAL["plum"]}" stroke-width="1.3"/>'
        )
        ax_b.scatter([va], [ya], PAL["plum"], r=2.5, marker="square")
        fw = "700" if k == "M6" else "400"
        ax_b.els.append(
            f'<text x="{ax_b.tx(vg) + 4.5:.1f}" y="{ax_b.ty(yg) + 2.4:.1f}" font-size="7.1" font-weight="{fw}" fill="{PAL["teal"]}">{vg:.1f}</text>'
        )
        if k in ("M1", "M5", "M6"):
            ax_b.els.append(
                f'<text x="{ax_b.tx(va) + 4.5:.1f}" y="{ax_b.ty(ya) + 2.6:.1f}" font-size="7.1" font-weight="{fw}" fill="{PAL["plum"]}">{va:.0f}</text>'
            )
    ax_b.els.append(
        f'<rect x="{ax_b.tx(900):.1f}" y="{ax_b.ty(2.25):.1f}" width="102" height="31" rx="3.5" '
        f'fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.7"/>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(900) + 51:.1f}" y="{ax_b.ty(2.25) + 11.5:.1f}" text-anchor="middle" font-size="7.0" font-weight="700" fill="#0F172A">'
        f'Zero SVD in truth</text>'
    )
    ax_b.els.append(
        f'<text x="{ax_b.tx(900) + 51:.1f}" y="{ax_b.ty(2.25) + 23.0:.1f}" text-anchor="middle" font-size="7.0" font-weight="700" fill="{PAL["teal"]}">'
        f'Ours SNR = 48.5 dB</text>'
    )

    # --- Panel c: Tier-3 10-Heat Real Blind Impulse Holdout ---
    r_keys = ["M4", "M1", "M3", "M5", "M6"]
    r_lbls = [
        "2D Tensor B-Spline (M4)",
        "2D Median + SG (M1)",
        "Unwhitened SVD (M3)",
        "CubicSpline SVD (M5)",
        "★ Ours: WLR-PCHIP (M6)",
    ]
    col_map = {
        "M4": "M4_BSpline_Pixel_RMSE",
        "M1": "M1_Pixel_RMSE",
        "M3": "M3_Unwhitened_Pixel_RMSE",
        "M5": "M5_WhittakerSpline_Pixel_RMSE",
        "M6": "M6_Proposed_Pixel_RMSE",
    }
    n_c = len(r_keys)
    ax_c = SVGAxes(312, 120, (40.0, 8200.0), (-0.55, n_c - 0.45), margin=(104, 10, 23, 4), xscale="log")
    y_pos_c = [n_c - 1 - i for i in range(n_c)]
    nf_lo = float(real_cv["Raw_NoiseFloor_ADC"].min())
    nf_hi = float(real_cv["Raw_NoiseFloor_ADC"].max())
    cid_c = ax_c.add_clip("c_t3")
    ax_c.vband(nf_lo, nf_hi, PAL["teal"], 0.18, cid_c)
    ax_c.draw_grid_and_axes(
        [50, 100, 500, 1000, 3000],
        y_pos_c,
        xtick_labels=["50", "100", "500", "10³", "3×10³"],
        ytick_labels=r_lbls,
        xlabel="← Lower is better · 10-heat blind repair RMSE (counts)",
        grid_y=False,
    )
    rng_j = np.random.default_rng(2026)
    bar_cols = ["#94A3B8", "#94A3B8", PAL["sapphire"], PAL["amber"], PAL["vermilion"]]
    for i, rk in enumerate(r_keys):
        yp = y_pos_c[i]
        rm = float(real_sum.loc[rk, "Mean_120Px_RealHoldout_RMSE"])
        x0_b, x1_b = ax_c.tx(40.0), ax_c.tx(rm)
        yb_top = ax_c.ty(yp + 0.24)
        yb_h = abs(ax_c.ty(yp - 0.24) - yb_top)
        ax_c.els.append(
            f'<rect x="{x0_b:.1f}" y="{yb_top:.1f}" width="{x1_b - x0_b:.1f}" height="{yb_h:.1f}" '
            f'rx="2" fill="{bar_cols[i]}" fill-opacity="0.80"/>'
        )
        cname = col_map.get(rk, "")
        if cname in real_cv.columns:
            pts = real_cv[cname].to_numpy()
            jit = rng_j.uniform(-0.13, 0.13, size=len(pts))
            ax_c.scatter(pts, np.full_like(pts, yp) + jit, "#0F172A", r=1.9, stroke="#FFFFFF", sw=0.4, opacity=0.65)
            lbl_x = max(rm, float(np.max(pts)))
        else:
            lbl_x = rm
        fw = "700" if rk == "M6" else "400"
        col_t = PAL["vermilion"] if rk == "M6" else "#1E293B"
        ax_c.els.append(
            f'<text x="{ax_c.tx(lbl_x) + 4.5:.1f}" y="{ax_c.ty(yp) + 2.8:.1f}" font-size="7.2" font-weight="{fw}" fill="{col_t}">{rm:.1f}</text>'
        )

    ax_c.els.append(
        f'<rect x="{ax_c.tx(295.0):.1f}" y="{ax_c.ty(0.28):.1f}" width="118" height="16" rx="2.5" '
        f'fill="#ECFDF5" stroke="{PAL["teal"]}" stroke-width="0.65"/>'
    )
    ax_c.els.append(
        f'<text x="{ax_c.tx(295.0) + 59:.1f}" y="{ax_c.ty(0.28) + 11.0:.1f}" text-anchor="middle" '
        f'font-size="6.8" font-weight="700" fill="#065F46">← Hardware noise floor ({nf_lo:.0f}–{nf_hi:.0f})</text>'
    )

    # --- Panel d: Continuous Off-Grid Midpoint Ringing ---
    ov_lbls = [
        "CubicSpline SVD (M5)",
        "2D Tensor B-Spline (M4)",
        "Unwhitened + PCHIP (M3)",
        "★ Ours: WLR-PCHIP (M6)",
    ]
    ov_mean = [2819.99, 660.13, 134.98, 15.13]
    ov_max = [3789.16, 1464.86, 270.69, 49.71]
    n_d = len(ov_lbls)
    ax_d = SVGAxes(312, 120, (8.0, 32000.0), (-0.55, n_d - 0.45), margin=(104, 10, 23, 4), xscale="log")
    y_pos_d = [n_d - 1 - i for i in range(n_d)]
    ax_d.draw_grid_and_axes(
        [10, 100, 1000, 5000],
        y_pos_d,
        xtick_labels=["10", "10²", "10³", "5×10³"],
        ytick_labels=ov_lbls,
        xlabel="← Less ringing · 3D surface overshoot at <tspan font-style='italic'>t</tspan><tspan font-size='6.0' dy='1.8'>i+1/2</tspan><tspan dy='-1.8'></tspan>",
        grid_y=False,
    )
    ax_d.hband(-0.44, 0.44, PAL["vermilion"], 0.11)
    d_cols = [PAL["plum"], PAL["amber"], PAL["sapphire"], PAL["vermilion"]]
    for i, (vm, vx) in enumerate(zip(ov_mean, ov_max)):
        yp = y_pos_d[i]
        py = ax_d.ty(yp)
        ax_d.els.append(
            f'<line x1="{ax_d.tx(vm):.1f}" y1="{py:.1f}" x2="{ax_d.tx(vx):.1f}" y2="{py:.1f}" '
            f'stroke="#94A3B8" stroke-width="2.4" stroke-linecap="round"/>'
        )
        ax_d.els.append(
            f'<line x1="{ax_d.tx(vx):.1f}" y1="{py - 4:.1f}" x2="{ax_d.tx(vx):.1f}" y2="{py + 4:.1f}" '
            f'stroke="#475569" stroke-width="1.3"/>'
        )
        ax_d.scatter([vm], [yp], d_cols[i], r=3.3)
        fw = "700" if i == 3 else "400"
        col_t = PAL["vermilion"] if i == 3 else "#1E293B"
        ax_d.els.append(
            f'<text x="{ax_d.tx(vx) + 5.0:.1f}" y="{py + 2.8:.1f}" font-size="7.1" font-weight="{fw}" fill="{col_t}">'
            f'{vm:.1f} (max {vx:.0f})</text>'
        )
    ax_d.els.append(
        f'<rect x="{ax_d.tx(420):.1f}" y="{ax_d.ty(0.55):.1f}" width="112" height="19" rx="3" '
        f'fill="#FFF7ED" stroke="{PAL["vermilion"]}" stroke-width="0.75"/>'
    )
    ax_d.els.append(
        f'<text x="{ax_d.tx(420) + 56:.1f}" y="{ax_d.ty(0.55) + 12.5:.1f}" text-anchor="middle" '
        f'font-size="7.1" font-weight="700" fill="#9A3412">−99.5% spline ringing</text>'
    )

    bm_html = f"""
    <div style="padding:3px 6px; display:grid; grid-template-columns:1fr 1fr; gap:6px 10px; height:100%;">
      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">a</span>
          <span class="p-ttl">Injected 4-defect repair on real heat Att02</span>
        </div>
        <div class="leg-row">
          <span class="leg-item" style="color:{PAL['sapphire']};">● Clean-pixel RMSE (21.3× drop)</span>
          <span class="leg-item" style="color:{PAL['vermilion']};">◆ All-pixel RMSE</span>
        </div>
        {ax_a.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">b</span>
          <span class="p-ttl">Physics radiative simulation (rank = 65)</span>
        </div>
        <div class="leg-row">
          <span class="leg-item" style="color:{PAL['teal']};">● Global RMSE</span>
          <span class="leg-item" style="color:{PAL['plum']};">■ Defect-zone RMSE</span>
        </div>
        {ax_b.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">c</span>
          <span class="p-ttl">All-10-heat blind pixel holdout (Att01–10)</span>
        </div>
        <div class="leg-row">
          <span class="leg-item"><span class="sw-box" style="background:{PAL['vermilion']};"></span>10-heat mean</span>
          <span class="leg-item">● Each heat (Att01–10)</span>
        </div>
        {ax_c.to_svg()}
      </div>

      <div class="panel">
        <div class="panel-hdr">
          <span class="p-let">d</span>
          <span class="p-ttl">3D surface inter-frame smoothness (t<sub>i+1/2</sub>)</span>
        </div>
        <div class="leg-row">
          <span class="leg-item">● 10-heat mean overshoot</span>
          <span class="leg-item" style="color:#64748B;"><b>|</b> Worst-heat max</span>
        </div>
        {ax_d.to_svg()}
      </div>
    </div>
    """
    render_html_figure(bm_html, "q1_blind_benchmark", width_in=6.75, height_in=3.45, png_dpi=420)


def build_q1_3d_surfaces() -> None:
    """
    Hybrid Vector-Raster PDFs (Nature Photonics style):
    High-DPI 3D surface meshes embedded cleanly inside vector cards with pure vector
    headers, Converter 6B/6C badges, callout arrows, and SVG inferno gradient colorbar.
    """
    src_dir = ROOT / "results" / "q1_v22" / "figures"
    tags = [
        ("Att01_6B03205", "a", "Att01", "6B03205", "6B"),
        ("Att02_6B03206", "b", "Att02", "6B03206", "6B"),
        ("Att03_6B03270", "c", "Att03", "6B03270", "6B"),
        ("Att04_6B03271", "d", "Att04", "6B03271", "6B"),
        ("Att05_6C02057", "e", "Att05*", "6C02057", "6C"),
        ("Att06_6C02058", "f", "Att06", "6C02058", "6C"),
        ("Att07_6C02059", "g", "Att07*", "6C02059", "6C"),
        ("Att08_6C02060", "h", "Att08", "6C02060", "6C"),
        ("Att09_6C02107", "i", "Att09", "6C02107", "6C"),
        ("Att10_6C02108", "j", "Att10", "6C02108", "6C"),
    ]

    mosaic_path = src_dir / "q1_all10_surfaces.png"
    mw, mh = 5408.0, 2478.0
    col_x0 = [78, 1097, 2117, 3136, 4156]
    row_y0 = [426, 1583]

    cards = []
    for idx_t, (fname, let, short, hid, grp) in enumerate(tags):
        r_i, c_i = divmod(idx_t, 5)
        x0_px, y0_px = col_x0[c_i], row_y0[r_i]
        cbox = (x0_px / mw, y0_px / mh, (x0_px + 886) / mw, (y0_px + 818) / mh)
        uri = png_to_data_uri(mosaic_path, crop_box=cbox)
        bcol = PAL["sapphire"] if grp == "6B" else PAL["vermilion"]
        bg = "#EFF6FF" if grp == "6B" else "#FFF7ED"
        cards.append(f"""
        <div style="border:0.75px solid #E2E8F0; border-radius:4px; padding:2px 2.5px 1px 2.5px; display:flex; flex-direction:column; background:#FFFFFF;">
          <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:1px;">
            <span style="font-size:7.6pt; font-weight:700; color:#0F172A;">{let} <span style="font-size:6.2pt; color:{bcol};">{short}</span></span>
            <span style="font-size:5.3pt; font-weight:700; color:{bcol}; background:{bg}; padding:0.5px 3px; border-radius:2.5px;">{hid}</span>
          </div>
          <img src="{uri}" style="width:100%; height:92px; object-fit:contain; display:block;"/>
        </div>
        """)

    all10_html = f"""
    <div style="padding:3px 4px; height:100%; display:flex; flex-direction:column; gap:3px;">
      <div style="display:flex; align-items:center; justify-content:space-between; font-size:6.1pt; color:#475569; padding:0 2px;">
        <span><b>Restored 3D Flame Surfaces</b> · log<sub>10</sub>(1 + <i class="m">Î</i>) on 343–1022.5 nm (0–820 s)</span>
        <span><b style="color:{PAL['sapphire']};">■ 6B</b> &nbsp; <b style="color:{PAL['vermilion']};">■ 6C</b> (*reblow split)</span>
      </div>
      <div style="display:grid; grid-template-columns:repeat(5, 1fr); gap:4px; flex:1;">
        {''.join(cards)}
      </div>
    </div>
    """
    render_html_figure(all10_html, "q1_all10_surfaces", width_in=4.45, height_in=2.65, png_dpi=450)

    # --- Att05_6C02057_surface.pdf (2.22 x 2.65 in, exact height match & exact Z_MAX = 5.1 scale!) ---
    uri5 = png_to_data_uri(src_dir / "Att05_6C02057_surface.png", crop_box=(0.02, 0.17, 0.81, 0.96))
    # Exact colorbar tick positions for NORM_3D = Normalize(vmin=0.0, vmax=5.1) over y in [32.0, 178.0]
    cb_y0, cb_h, z_max = 32.0, 146.0, 5.1
    cb_ticks = []
    for zv in [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]:
        yy = cb_y0 + cb_h * (z_max - zv) / z_max
        cb_ticks.append(f'<line x1="180.5" y1="{yy:.2f}" x2="182.8" y2="{yy:.2f}" stroke="#334155" stroke-width="0.65"/>')
        cb_ticks.append(f'<text x="184.2" y="{yy + 2.4:.2f}" font-size="6.8" fill="#334155">{zv:.1f}</text>')
    # Mark 16-bit ADC ceiling log10(1 + 65535) = 4.8165 on colorbar
    y_sat = cb_y0 + cb_h * (z_max - math.log10(65536.0)) / z_max
    cb_ticks.append(f'<line x1="172.0" y1="{y_sat:.2f}" x2="180.5" y2="{y_sat:.2f}" stroke="#0F172A" stroke-width="0.9" stroke-dasharray="1.6,1.2"/>')

    att05_html = f"""
    <div style="padding:3px 4px; height:100%; display:flex; flex-direction:column;">
      <div class="panel-hdr" style="margin-bottom:2px;">
        <span class="p-let">k</span>
        <span class="p-ttl" style="font-size:7.1pt;">Att05 dual-blow surface</span>
        <span class="p-sub" style="font-size:6.0pt; color:{PAL['vermilion']}; font-weight:700;">PAVA clock</span>
      </div>
      <div style="position:relative; flex:1; display:flex; align-items:center;">
        <svg width="204" height="222" viewBox="0 0 204 222">
          <defs>
            <linearGradient id="infGrad" x1="0" y1="1" x2="0" y2="0">
              <stop offset="0%" stop-color="#000004"/>
              <stop offset="25%" stop-color="#420A68"/>
              <stop offset="50%" stop-color="#932667"/>
              <stop offset="75%" stop-color="#DD513A"/>
              <stop offset="92%" stop-color="#FCA50A"/>
              <stop offset="100%" stop-color="#FCFFA4"/>
            </linearGradient>
            <marker id="arrA5" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0F172A"/>
            </marker>
            <marker id="arrV5" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{PAL['vermilion']}"/>
            </marker>
          </defs>
          <image href="{uri5}" x="0" y="14" width="166" height="196" preserveAspectRatio="xMidYMid meet"/>

          <!-- Pure vector callout pointing squarely onto the restored K I 766.5 nm yellow-white spike crest -->
          <rect x="4" y="4" width="96" height="15" rx="2.5" fill="#EFF6FF" stroke="{PAL['sapphire']}" stroke-width="0.7"/>
          <text x="52" y="14" text-anchor="middle" font-size="6.8" font-weight="700" fill="#1E3A8A">Restored K I &gt; 65,535</text>
          <line x1="68" y1="19" x2="100" y2="62.5" stroke="#0F172A" stroke-width="0.95" marker-end="url(#arrA5)"/>

          <!-- Pure vector callout: Reblow (s = 1) in clean upper-right open space -->
          <rect x="104" y="24" width="65" height="15" rx="2.5" fill="#FFF7ED" stroke="{PAL['vermilion']}" stroke-width="0.7"/>
          <text x="136.5" y="34" text-anchor="middle" font-size="6.8" font-weight="700" fill="#9A3412">Reblow (s = 1)</text>
          <line x1="141" y1="39" x2="145" y2="107.5" stroke="{PAL['vermilion']}" stroke-width="0.95" marker-end="url(#arrV5)"/>

          <!-- Pure vector Inferno Colorbar scaled strictly to [0.0, 5.1] (Z_MAX = 5.1) -->
          <rect x="172" y="{cb_y0:.1f}" width="8.5" height="{cb_h:.1f}" fill="url(#infGrad)" stroke="#334155" stroke-width="0.7"/>
          {''.join(cb_ticks)}
          <text x="200.5" y="105" text-anchor="middle" font-size="7.1" fill="#1E293B" transform="rotate(-90 200.5 105)">log₁₀(1 + Î) (counts)</text>
        </svg>
      </div>
    </div>
    """
    render_html_figure(att05_html, "Att05_6C02057_surface", width_in=2.22, height_in=2.65, png_dpi=650)


if __name__ == "__main__":
    build_q1_slices_and_scree()
    build_q1_blind_benchmark()
    build_q1_3d_surfaces()
