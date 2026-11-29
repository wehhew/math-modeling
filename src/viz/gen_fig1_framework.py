# -*- coding: utf-8 -*-
"""
Generate Nature Portfolio Flagship Figure 1 (`paper/figures/fig_framework.pdf` + `.png`):
Combines:
  - Panel `a`: Clean studio 3D cutaway scientific illustration (`bof_cutaway_clean.png`
    from `image-generator`) + razor-sharp borderless vector leader-line callouts & formulas.
  - Panels `b`–`e`: Visual data-transformation pipeline using REAL miniature plots from
    `results/` (no clunky SaaS web-dashboard bullet lists!), plus closed-loop feedback
    into the elbow Raman N2 purge valve.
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

from src.viz.svg_pdf_engine import PAL, SVGAxes, png_to_data_uri, render_html_figure


def build_fig1_framework() -> None:
    bof_uri = png_to_data_uri(Path(__file__).resolve().parent / "assets" / "bof_cutaway_clean.png")
    surf_uri = png_to_data_uri(
        ROOT / "results" / "q1_v22" / "figures" / "Att05_6C02057_surface.png",
        crop_box=(0.04, 0.19, 0.80, 0.94),
    )

    # --- Load real miniature trajectories from repository `results/` ---
    # Mini b: Att05 PAVA physical clock vs nominal 0.5s clock across primary + reblow
    df_a5 = pd.read_csv(ROOT / "results" / "q2_v20" / "six_curves" / "Att05_6C02057_six_curves_0p25s_full.csv")
    # Subsample primary & reblow V_O2(t_phys)
    d5_p = df_a5[df_a5["segment_id"] == 0].iloc[::25]
    d5_r = df_a5[df_a5["segment_id"] == 1].iloc[::4]

    ax_b = SVGAxes(146, 68, (0, 810), (0, 3600), margin=(26, 4, 16, 3))
    cb = ax_b.add_clip("cb_f1")
    ax_b.draw_grid_and_axes([0, 350, 700], [0, 1700, 3400], ytick_labels=["0", "1.7k", "3.4k"])
    # Nominal naive compressed trajectory (375.5 s) vs PAVA physical trajectory (716.2 s)
    t_naive = d5_p["t_phys_seg_s"].to_numpy() * (375.5 / max(float(d5_p["t_phys_seg_s"].max()), 1.0))
    v_p = d5_p["V_O2_seg_m3"].to_numpy()
    ax_b.polyline(t_naive, v_p, "#94A3B8", sw=1.1, dash="2.5,2", clip_id=cb)
    ax_b.polyline(d5_p["t_phys_seg_s"].to_numpy(), v_p, PAL["sapphire"], sw=1.45, clip_id=cb)
    # Reblow segment shifted after 746 s
    ax_b.vband(720, 750, "#F1F5F9", 0.9, cb)
    ax_b.polyline(
        752.0 + d5_r["t_phys_seg_s"].to_numpy() * 2.0,
        3390.7 + d5_r["V_O2_seg_m3"].to_numpy(),
        PAL["vermilion"],
        sw=1.55,
        clip_id=cb,
    )
    ax_b.els.append(f'<text x="30" y="14" font-size="6.6" fill="#64748B">Naive 0.5s</text>')
    ax_b.els.append(f'<text x="78" y="45" font-size="6.8" font-weight="700" fill="{PAL["sapphire"]}">PAVA <tspan font-style="italic">t</tspan><tspan font-size="5.0" dy="1.3">phys</tspan></text>')
    ax_b.els.append(f'<text x="90" y="13" font-size="6.5" font-weight="700" fill="{PAL["vermilion"]}">Reblow</text>')

    # Mini d: Real MPN beat-spike elimination + monotone FOPDT curve
    df_n4 = pd.read_csv(ROOT / "results" / "q2_v20" / "tables" / "n4_synthetic_series.csv")
    sub_n4 = df_n4[(df_n4["t_s"] >= 45) & (df_n4["t_s"] <= 115)]
    ax_d = SVGAxes(146, 68, (45, 115), (0.0, 9.8), margin=(22, 4, 16, 3))
    cd = ax_d.add_clip("cd_f1")
    ax_d.draw_grid_and_axes([50, 80, 110], [0, 4.5, 9])
    ax_d.polyline(sub_n4["t_s"], sub_n4["q_naive_m3s"], "#CBD5E1", sw=0.85, clip_id=cd)
    ax_d.polyline(sub_n4["t_s"], sub_n4["q_tv_selected_m3s"], PAL["vermilion"], sw=1.45, clip_id=cd)
    ax_d.els.append(f'<text x="27" y="13" font-size="6.6" fill="#64748B">12 s PLC beats</text>')
    ax_d.els.append(f'<text x="84" y="44" font-size="6.8" font-weight="700" fill="{PAL["vermilion"]}">MPN <tspan font-style="italic">Q̃</tspan><tspan font-size="5.0" dy="1.3">O₂</tspan></text>')

    # Mini e: Real Att08 out-of-sample CO & CO2 soft-sensor prediction (`q3_summary_metrics.json`)
    q3_js = json.loads((ROOT / "results" / "q3" / "q3_summary_metrics.json").read_text(encoding="utf-8"))
    tr8 = q3_js["trajectories"]["Att08_6C02060"]
    t8 = np.array(tr8["t_pri"])[::6]
    y_co8 = np.array(tr8["y_co_aligned"])[::6]
    p_co8 = np.array(tr8["pred_co"])[::6]
    y_co28 = np.array(tr8["y_co2_aligned"])[::6]
    p_co28 = np.array(tr8["pred_co2"])[::6]

    ax_e = SVGAxes(146, 68, (0, 700), (0, 72), margin=(22, 4, 16, 3))
    ce = ax_e.add_clip("ce_f1")
    ax_e.vband(648, 700, PAL["amber"], 0.22, ce)
    ax_e.draw_grid_and_axes([0, 350, 700], [0, 35, 70])
    ax_e.polyline(t8, y_co8, "#334155", sw=0.95, opacity=0.75, clip_id=ce)
    ax_e.polyline(t8, p_co8, PAL["sapphire"], sw=1.35, clip_id=ce)
    ax_e.polyline(t8, y_co28, "#64748B", sw=0.85, opacity=0.70, clip_id=ce)
    ax_e.polyline(t8, p_co28, PAL["teal"], sw=1.25, clip_id=ce)
    ax_e.els.append(f'<text x="27" y="14" font-size="6.7" font-weight="700" fill="{PAL["sapphire"]}">CO (R̄²=0.866)</text>')
    ax_e.els.append(f'<text x="27" y="24" font-size="6.6" font-weight="700" fill="{PAL["teal"]}">CO₂ (0.726)</text>')
    ax_e.els.append(f'<text x="103" y="13" font-size="6.3" font-weight="700" fill="#9A3412">36.7s lead</text>')

    extra_css = """
    .fig-root {
      width: 6.75in;
      height: 4.50in;
      background: #FFFFFF;
      display: flex;
      flex-direction: column;
      padding: 2px 4px 5px 4px;
      gap: 3px;
    }
    .pipe-band {
      display: grid;
      grid-template-columns: 1fr 10px 1fr 10px 1fr 10px 1fr;
      align-items: stretch;
      border-top: 1px solid #E2E8F0;
      padding-top: 5px;
      flex: 1;
    }
    .p-sep {
      display: flex;
      align-items: center;
      justify-content: center;
      color: #94A3B8;
      font-size: 9pt;
      font-weight: 700;
    }
    .p-col {
      display: flex;
      flex-direction: column;
      padding: 0 3px;
      gap: 2px;
    }
    .p-visual {
      height: 70px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .p-cap {
      font-size: 6.0pt;
      line-height: 1.25;
      color: #334155;
    }
    .p-tag {
      display: inline-block;
      margin-top: 1.5px;
      font-size: 5.8pt;
      font-weight: 700;
      color: #0F172A;
      background: #F1F5F9;
      border-radius: 3px;
      padding: 1px 4px;
    }
    """

    # Top SVG (`640 x 252`) overlaying razor-sharp Nature leader lines on `bof_cutaway_clean.png`
    # Image placed at x=62, y=6, width=445, height=248 (aspect 1376:768 = 1.7917 -> 445 x 248.4)
    # Let's compute exact SVG target points:
    #   ix(u) = 62 + u * 445,  iy(v) = 6 + v * 248
    #   Lance top:       u=0.228, v=0.15 -> (163.5, 43.2)
    #   Cyan O2 jet:     u=0.228, v=0.65 -> (163.5, 167.2)
    #   Molten bath:     u=0.233, v=0.81 -> (165.7, 206.9)
    #   Optical lens:    u=0.358, v=0.495 -> (221.3, 128.8)
    #   Prism rainbow:   u=0.568, v=0.715 -> (314.8, 183.3)
    #   Duct streamlines:u=0.540, v=0.285 -> (302.3, 76.7)
    #   Raman green beam:u=0.835, v=0.614 -> (433.6, 158.3)
    #   N2 purge valve:  u=0.919, v=0.530 -> (471.0, 137.4)
    top_svg = f"""
    <svg width="640" height="252" viewBox="0 0 640 252">
      <defs>
        <marker id="dotS" viewBox="0 0 6 6" refX="3" refY="3" markerWidth="4.2" markerHeight="4.2">
          <circle cx="3" cy="3" r="2.3" fill="#1E293B"/>
        </marker>
        <marker id="dotV" viewBox="0 0 6 6" refX="3" refY="3" markerWidth="4.2" markerHeight="4.2">
          <circle cx="3" cy="3" r="2.3" fill="{PAL['vermilion']}"/>
        </marker>
        <marker id="dotB" viewBox="0 0 6 6" refX="3" refY="3" markerWidth="4.2" markerHeight="4.2">
          <circle cx="3" cy="3" r="2.3" fill="{PAL['sapphire']}"/>
        </marker>
        <marker id="dotT" viewBox="0 0 6 6" refX="3" refY="3" markerWidth="4.2" markerHeight="4.2">
          <circle cx="3" cy="3" r="2.3" fill="{PAL['teal']}"/>
        </marker>
        <marker id="arrUp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{PAL['indigo']}"/>
        </marker>
      </defs>

      <!-- Clean studio 3D cutaway scientific illustration -->
      <image href="{bof_uri}" x="66" y="4" width="438" height="244" preserveAspectRatio="xMidYMid meet"/>

      <!-- Panel letter a (Nature top-left bold lowercase) -->
      <text x="4" y="16" font-size="13.5" font-weight="700" fill="#0F172A">a</text>
      <text x="19" y="15.5" font-size="9.2" font-weight="700" fill="#0F172A">BOF Dual-Modal Sensing</text>

      <!-- Callout 1 (Top-Left): Supersonic O2 Lance & PLC Totalizer -->
      <polyline points="118,45 165,45" fill="none" stroke="{PAL['sapphire']}" stroke-width="0.9" marker-end="url(#dotB)"/>
      <text x="4" y="42" font-size="8.2" font-weight="700" fill="{PAL['sapphire']}">Supersonic O₂ Lance</text>
      <text x="4" y="53" font-size="7.3" fill="#334155">PLC totalizer <tspan font-style="italic">V</tspan><tspan font-size="5.5" dy="1.5">O₂</tspan><tspan dy="-1.5">(</tspan><tspan font-style="italic">t</tspan><tspan>)</tspan></text>
      <text x="4" y="63" font-size="6.9" fill="#64748B">Async latch <tspan font-style="italic">T</tspan><tspan font-size="5.2" dy="1.4">PLC</tspan><tspan dy="-1.4"> ≈ 0.958 s</tspan></text>

      <!-- Callout 2 (Lower-Left): Converter Vessel & Molten Bath -->
      <polyline points="96,204 166,204" fill="none" stroke="#334155" stroke-width="0.85" marker-end="url(#dotS)"/>
      <text x="4" y="186" font-size="8.2" font-weight="700" fill="#0F172A">BOF Bath (&gt;1600 °C)</text>
      <text x="4" y="196.5" font-size="7.1" fill="#334155">C, Si, Mn oxidation</text>
      <text x="4" y="206.5" font-size="7.0" font-weight="700" fill="{PAL['sapphire']}">6B: <tspan font-weight="400" fill="#475569">Att01–04 (4 heats)</tspan></text>
      <text x="4" y="216.0" font-size="7.0" font-weight="700" fill="{PAL['vermilion']}">6C: <tspan font-weight="400" fill="#475569">Att05–10 (6 heats)</tspan></text>

      <!-- Callout 3 (Top-Right over horizontal duct): Variable-Velocity Off-Gas Transport -->
      <polyline points="318,39 304,69" fill="none" stroke="{PAL['sapphire']}" stroke-width="0.9" marker-end="url(#dotB)"/>
      <text x="278" y="15" font-size="8.3" font-weight="700" fill="#0F172A">Variable-Flow Exhaust Hood &amp; Cooling Duct</text>
      <text x="278" y="26" font-size="7.2" fill="#334155">Plug-flow advection + eddy mixing (<tspan font-style="italic">T</tspan><tspan font-size="5.4" dy="1.5">m</tspan><tspan dy="-1.5"> = 3.5 s): </tspan><tspan font-weight="700" fill="{PAL['sapphire']}">∂<tspan font-style="italic">τ</tspan>/∂<tspan font-style="italic">Q</tspan><tspan font-size="5.2" dy="1.4">O₂</tspan><tspan dy="-1.4"> &lt; 0</tspan></tspan></text>
      <text x="278" y="36.5" font-size="7.3" font-weight="700" fill="{PAL['sapphire']}"><tspan font-style="italic">τ</tspan><tspan font-size="5.4" dy="1.5">dead</tspan><tspan dy="-1.5">(</tspan><tspan font-style="italic">Q</tspan><tspan font-size="5.4" dy="1.5">O₂</tspan><tspan dy="-1.5">) = 21.42 + 86.35 / (0.85 + </tspan><tspan font-style="italic">Q</tspan><tspan font-size="5.4" dy="1.5">O₂</tspan><tspan dy="-1.5">) s</tspan></text>

      <!-- Callout 4 (Center arch pocket x=275..394, y=108..139, strictly clear on both sides!) -->
      <polyline points="271,110 240,124" fill="none" stroke="{PAL['vermilion']}" stroke-width="0.9" marker-end="url(#dotV)"/>
      <polyline points="340,139 340,147" fill="none" stroke="{PAL['vermilion']}" stroke-width="0.85" stroke-dasharray="1.8,1.4" marker-end="url(#dotV)"/>
      <text x="275" y="109" font-size="7.6" font-weight="700" fill="{PAL['vermilion']}">Modality 1 · Flame Spectrometer</text>
      <text x="275" y="118.5" font-size="6.9" font-weight="700" fill="#0F172A">Intensive State (<tspan font-style="italic">τ</tspan><tspan font-size="5.1" dy="1.3">opt</tspan><tspan dy="-1.3"> = 0 s)</tspan></text>
      <text x="275" y="127.5" font-size="6.65" fill="#334155">Blazed grating + 2047-ch CCD (2 Hz)</text>
      <text x="275" y="136.0" font-size="6.45" fill="#64748B">Na/K lines; 16-bit clip (65,535), dust</text>

      <!-- Callout 5 (Right of Elbow): Modality 2 Raman Analyzer -->
      <polyline points="502,84 460,84 434,155" fill="none" stroke="{PAL['teal']}" stroke-width="0.9" marker-end="url(#dotT)"/>
      <text x="506" y="79" font-size="8.2" font-weight="700" fill="#065F46">Modality 2 · Elbow Raman</text>
      <text x="506" y="90" font-size="7.2" font-weight="700" fill="{PAL['teal']}">Extensive Molar Scale</text>
      <text x="506" y="100.5" font-size="6.95" fill="#334155">Delayed CO &amp; CO₂ (m³/s, 2 Hz)</text>
      <text x="506" y="110.5" font-size="6.75" fill="#64748B">Eroded by abrasive off-gas dust</text>

      <!-- N2 Purge Shutter Callout + Closed-loop feedback arrow from bottom Stage e -->
      <polyline points="502,144 470,132" fill="none" stroke="{PAL['indigo']}" stroke-width="0.9" marker-end="url(#dotS)"/>
      <text x="506" y="143" font-size="8.0" font-weight="700" fill="{PAL['indigo']}">N₂ Purge-and-Pulse Valve</text>
      <text x="506" y="153.5" font-size="6.95" fill="#334155">10 s Raman pulse every 150 s</text>
      <text x="506" y="163.5" font-size="7.05" font-weight="700" fill="{PAL['indigo']}">5.51% duty → 18.2× probe life</text>

      <!-- Closed-loop feedback dashed path rising from Stage e up to N2 valve -->
      <path d="M 568 242 L 568 171" fill="none" stroke="{PAL['indigo']}" stroke-width="1.1" stroke-dasharray="3.5,2.2" marker-end="url(#arrUp)"/>
      <text x="573" y="210" font-size="6.7" font-weight="700" fill="{PAL['indigo']}">1D Kalman</text>
      <text x="573" y="219" font-size="6.7" font-weight="700" fill="{PAL['indigo']}">pulse update</text>
    </svg>
    """

    body = f"""
    <div class="fig-root">
      {top_svg}

      <div style="display:flex; align-items:center; justify-content:center; margin: -2px 0 1px 0;">
        <span style="background:#FFF7ED; border:0.8px solid {PAL['vermilion']}; color:#9A3412; font-size:6.3pt; font-weight:700; padding:1px 10px; border-radius:99px;">
          Causal Prefix Filtration &#x2131;<sub>t</sub> (<i class="m">u</i> &le; <i class="m">t</i>) &amp; 10-Fold Nested LOHO Firewall (Zero Test-Heat Off-Gas / Future Leakage)
        </span>
      </div>

      <!-- Bottom Visual Data-Transformation Pipeline (Panels b-e, Nature Communications style) -->
      <div class="pipe-band">
        <!-- Panel b -->
        <div class="p-col">
          <div class="panel-hdr">
            <span class="p-let">b</span>
            <span class="p-ttl">Coordinate Foundation</span>
          </div>
          <div class="p-visual">{ax_b.to_svg()}</div>
          <div class="p-cap">
            Reblow split (<i class="m">s</i>&isin;{{0,1}}), PAVA clock (&Delta;<i class="m">t</i>&ge;0.5 s), 1-param NIST shift &rarr; 1360-ch &Lambda;<sub>com</sub>.
            <div><span class="p-tag">0/44 false splits · RMSE 8.5 s</span></div>
          </div>
        </div>

        <div class="p-sep">&rarr;</div>

        <!-- Panel c -->
        <div class="p-col">
          <div class="panel-hdr">
            <span class="p-let">c</span>
            <span class="p-ttl">WLR-PCHIP-FBS (Q1)</span>
          </div>
          <div class="p-visual">
            <img src="{surf_uri}" style="height:68px; width:auto; object-fit:contain;"/>
          </div>
          <div class="p-cap">
            4-defect mask, whitened GD SVD (<i class="m">K</i>=12–19), active-set Na/K &ge; 65,535, <i class="m">C</i><sup>1,2</sup> surface.
            <div><span class="p-tag" style="background:#ECFDF5; color:#065F46;">48.5 dB SNR · −99.5% ringing</span></div>
          </div>
        </div>

        <div class="p-sep">&rarr;</div>

        <!-- Panel d -->
        <div class="p-col">
          <div class="panel-hdr">
            <span class="p-let">d</span>
            <span class="p-ttl">MPN + FOPDT (Q2)</span>
          </div>
          <div class="p-visual">{ax_d.to_svg()}</div>
          <div class="p-cap">
            Pentadiagonal barrier Newton <i class="m">Q̃</i><sub>O₂</sub> &amp; invertible volume-domain integral lag <i class="m">τ</i><sub>dead</sub>(<i class="m">Q</i><sub>O₂</sub>).
            <div><span class="p-tag" style="background:#EFF6FF; color:#1E3A8A;">9/9 LOHO wins (<i class="m">p</i> = 0.0020)</span></div>
          </div>
        </div>

        <div class="p-sep">&rarr;</div>

        <!-- Panel e -->
        <div class="p-col">
          <div class="panel-hdr">
            <span class="p-let">e</span>
            <span class="p-ttl">H-EB-MoE Fusion (Q3)</span>
          </div>
          <div class="p-visual">{ax_e.to_svg()}</div>
          <div class="p-cap">
            Sobolev <i class="m">W</i><sub>2</sub><sup>2</sup> line state, 10/10 vessel routing, Group-DRO EB shrinkage &amp; pulse scheduler.
            <div><span class="p-tag" style="background:#FFF7ED; color:#9A3412;"><i class="m">R̄</i>²<sub>C<sub>tot</sub></sub> = 0.905 · 18.2&times; probe life</span></div>
          </div>
        </div>
      </div>
    </div>
    """

    render_html_figure(body, "fig_framework", width_in=6.75, height_in=4.50, extra_css=extra_css, png_dpi=420)


if __name__ == "__main__":
    build_fig1_framework()
