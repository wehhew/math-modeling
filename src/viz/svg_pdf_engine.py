# -*- coding: utf-8 -*-
r"""
Editorial HTML5 + CSS Grid + Data-Driven Inline SVG -> Vector PDF & High-DPI PNG Engine.

Uses local Google Chrome / Microsoft Edge headless Skia PDF engine (`--print-to-pdf`)
plus PyMuPDF (`pymupdf`) to produce:
  1. Infinite-resolution 1:1 print-scale Vector PDF (`paper/figures/<stem>.pdf`)
     for LaTeX `\includegraphics{figures/<stem>.pdf}` (razor-sharp at 800%+ zoom).
  2. Lossless 400-DPI PNG (`paper/figures/<stem>.png` & Artifact `figures/<stem>.png`)
     for CI dimension gates (>= 1600 px), GitHub PR visual diffs, and Markdown translation.
"""
from __future__ import annotations

import base64
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import pymupdf as fitz
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER_FIGS = ROOT / "paper" / "figures"
_ART_ENV = os.environ.get("APMCM_ARTIFACT_DIR", "")
ART_FIGS = Path(_ART_ENV) if _ART_ENV else None


def _browser_candidates() -> list[Path]:
    cands: list[Path] = []
    env_bin = os.environ.get("CHROME_BIN", "")
    if env_bin:
        cands.append(Path(env_bin))
    for cmd in ("chrome", "google-chrome", "msedge", "chromium"):
        found = shutil.which(cmd)
        if found:
            cands.append(Path(found))
    for env_key, rel in (
        ("PROGRAMFILES", "Google/Chrome/Application/chrome.exe"),
        ("PROGRAMFILES(X86)", "Microsoft/Edge/Application/msedge.exe"),
        ("PROGRAMFILES", "Microsoft/Edge/Application/msedge.exe"),
        ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
    ):
        base = os.environ.get(env_key, "")
        if base:
            cands.append(Path(base) / rel)
    return cands

# Unified Nature Portfolio / Okabe-Ito Editorial Palette
PAL = {
    "vermilion": "#D55E00",
    "vermilion_soft": "#FFF1E6",
    "crimson": "#B91C1C",
    "sapphire": "#0072B2",
    "sapphire_soft": "#EBF5FF",
    "navy": "#0F172A",
    "deep_blue": "#1E3A8A",
    "teal": "#009E73",
    "teal_soft": "#ECFDF5",
    "amber": "#D97706",
    "amber_soft": "#FEF3C7",
    "sky": "#38BDF8",
    "plum": "#882255",
    "plum_soft": "#FDF2F8",
    "indigo": "#4338CA",
    "slate": "#64748B",
    "muted": "#94A3B8",
    "light_slate": "#CBD5E1",
    "hairline": "#E2E8F0",
    "grid": "#EEF2F6",
    "bg_card": "#F8FAFC",
    "ink": "#1E293B",
}


def find_browser() -> Path:
    for p in _browser_candidates():
        if p.is_file():
            return p
    raise FileNotFoundError("Neither Chrome nor Edge found for headless vector PDF export.")


BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  background: #FFFFFF;
  color: #1E293B;
  font-family: Arial, "Segoe UI", Helvetica, sans-serif;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
.math, i.m {
  font-family: "Times New Roman", Cambria, Georgia, serif;
  font-style: italic;
}
.panel {
  display: flex;
  flex-direction: column;
  background: #FFFFFF;
}
.panel-hdr {
  display: flex;
  align-items: baseline;
  gap: 5px;
  margin-bottom: 2px;
  line-height: 1.15;
}
.p-let {
  font-size: 10.5pt;
  font-weight: 700;
  color: #0F172A;
  flex-shrink: 0;
}
.p-ttl {
  font-size: 7.7pt;
  font-weight: 700;
  color: #1E293B;
  letter-spacing: -0.01em;
}
.p-sub {
  font-size: 6.7pt;
  font-weight: 400;
  color: #475569;
  margin-left: auto;
}
.leg-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  font-size: 6.4pt;
  color: #334155;
  margin-bottom: 2px;
}
.leg-item {
  display: inline-flex;
  align-items: center;
  gap: 3.5px;
  white-space: nowrap;
}
.sw-line {
  display: inline-block;
  width: 12px;
  height: 0;
  border-top: 1.8px solid currentColor;
}
.sw-dash {
  display: inline-block;
  width: 12px;
  height: 0;
  border-top: 1.6px dashed currentColor;
}
.sw-box {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 1.5px;
}
svg {
  display: block;
  overflow: visible;
}
svg text {
  font-family: Arial, "Segoe UI", Helvetica, sans-serif;
}
"""


def render_html_figure(
    body_html: str,
    stem: str,
    width_in: float = 6.75,
    height_in: float = 3.50,
    extra_css: str = "",
    png_dpi: int = 400,
) -> tuple[Path, Path]:
    """
    Render an HTML5 + Inline SVG document at exact `width_in x height_in` physical print scale
    into a single-page infinite-resolution Vector PDF (`paper/figures/<stem>.pdf`) and
    lossless high-DPI PNG (`paper/figures/<stem>.png` + Artifact sync).
    """
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    browser = find_browser()

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
@page {{
  size: {width_in:.4f}in {height_in:.4f}in;
  margin: 0;
}}
html, body {{
  width: {width_in:.4f}in;
  height: {height_in:.4f}in;
  overflow: hidden;
}}
{BASE_CSS}
{extra_css}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    pdf_out = PAPER_FIGS / f"{stem}.pdf"
    png_out = PAPER_FIGS / f"{stem}.png"

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        html_path = tmp_dir / f"{stem}.html"
        raw_pdf = tmp_dir / f"{stem}_raw.pdf"
        html_path.write_text(full_html, encoding="utf-8")

        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--no-pdf-header-footer",
            "--print-background",
            f"--print-to-pdf={raw_pdf.resolve()}",
            html_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        doc = fitz.open(raw_pdf)
        # Keep strictly page 0 and clean metadata/compression
        if len(doc) > 1:
            doc.select([0])
        doc.save(pdf_out, garbage=4, deflate=True)

        page = doc[0]
        pix = page.get_pixmap(dpi=png_dpi, alpha=False)
        pix.save(png_out)
        doc.close()

    if ART_FIGS is not None and ART_FIGS.is_dir():
        (ART_FIGS / f"{stem}.png").write_bytes(png_out.read_bytes())

    print(
        f"[VectorFig] {stem}: PDF={pdf_out.stat().st_size / 1024:.1f} KB | "
        f"PNG={pix.width}x{pix.height} px ({png_out.stat().st_size / 1024:.1f} KB)"
    )
    return pdf_out, png_out


def png_to_data_uri(path: Path, crop_box: tuple[float, float, float, float] | None = None) -> str:
    """Encode a raster image (e.g., smooth 3D shaded surface mesh) as base64 PNG URI for hybrid PDF."""
    from PIL import Image
    import io

    im = Image.open(path).convert("RGB")
    if crop_box is not None:
        w, h = im.size
        x0, y0, x1, y1 = crop_box
        im = im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# Lightweight Mathematical SVG Coordinate Mapper (`SVGAxes`)
# ---------------------------------------------------------------------------

import re


def _fmt_svg_sub(text: str) -> str:
    """Convert `X_sub` tokens in plain SVG axis strings to clean `<tspan>` subscripts."""
    if "<tspan" in text or "_" not in text:
        return text
    return re.sub(
        r"([A-Za-zΑ-Ωα-ωQ̃ṼÎR̄τλσΔ]+)_([A-Za-z0-9,+-]+|[O₂CO₂]+)",
        r'<tspan font-style="italic">\1</tspan><tspan font-size="6.2" dy="1.7">\2</tspan><tspan dy="-1.7"></tspan>',
        text,
    )


class SVGAxes:
    """
    Precision 2D linear / log10 coordinate canvas that emits clean, Nature-styled
    despined L-axes, hairline grids, vector polylines, confidence ribbons, and annotations.
    """

    def __init__(
        self,
        width: float,
        height: float,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        margin: tuple[float, float, float, float] = (38.0, 10.0, 26.0, 6.0),  # left, right, bottom, top
        xscale: str = "linear",
        yscale: str = "linear",
    ) -> None:
        self.w = float(width)
        self.h = float(height)
        self.ml, self.mr, self.mb, self.mt = margin
        self.pw = max(self.w - self.ml - self.mr, 1.0)
        self.ph = max(self.h - self.mt - self.mb, 1.0)
        self.xlim = xlim
        self.ylim = ylim
        self.xscale = xscale
        self.yscale = yscale
        self.els: list[str] = []
        self.defs: list[str] = []

    def tx(self, x: float | np.ndarray) -> float | np.ndarray:
        if self.xscale == "log":
            u = (np.log10(x) - math.log10(self.xlim[0])) / (math.log10(self.xlim[1]) - math.log10(self.xlim[0]))
        else:
            u = (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        return self.ml + u * self.pw

    def ty(self, y: float | np.ndarray) -> float | np.ndarray:
        if self.yscale == "log":
            v = (np.log10(y) - math.log10(self.ylim[0])) / (math.log10(self.ylim[1]) - math.log10(self.ylim[0]))
        else:
            v = (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return self.mt + (1.0 - v) * self.ph

    def add_clip(self, clip_id: str) -> str:
        self.defs.append(
            f'<clipPath id="{clip_id}"><rect x="{self.ml:.2f}" y="{self.mt:.2f}" '
            f'width="{self.pw:.2f}" height="{self.ph:.2f}"/></clipPath>'
        )
        return clip_id

    def draw_grid_and_axes(
        self,
        xticks: Sequence[float],
        yticks: Sequence[float],
        xtick_labels: Sequence[str] | None = None,
        ytick_labels: Sequence[str] | None = None,
        xlabel: str = "",
        ylabel: str = "",
        grid_x: bool = True,
        grid_y: bool = True,
        invert_y: bool = False,
    ) -> None:
        x0, x1 = self.ml, self.ml + self.pw
        y0, y1 = self.mt, self.mt + self.ph

        # Hairline grid
        if grid_x:
            for xv in xticks:
                px = float(self.tx(xv))
                if x0 - 0.5 <= px <= x1 + 0.5:
                    self.els.append(
                        f'<line x1="{px:.2f}" y1="{y0:.2f}" x2="{px:.2f}" y2="{y1:.2f}" '
                        f'stroke="{PAL["grid"]}" stroke-width="0.65"/>'
                    )
        if grid_y:
            for yv in yticks:
                py = float(self.ty(yv))
                if y0 - 0.5 <= py <= y1 + 0.5:
                    self.els.append(
                        f'<line x1="{x0:.2f}" y1="{py:.2f}" x2="{x1:.2f}" y2="{py:.2f}" '
                        f'stroke="{PAL["grid"]}" stroke-width="0.65"/>'
                    )

        # Despined L-frame (left + bottom spines)
        self.els.append(
            f'<path d="M {x0:.2f} {y0:.2f} L {x0:.2f} {y1:.2f} L {x1:.2f} {y1:.2f}" '
            f'fill="none" stroke="#2B3440" stroke-width="0.85" stroke-linecap="square"/>'
        )

        # X ticks & labels
        xlbls = xtick_labels if xtick_labels is not None else [f"{v:g}" for v in xticks]
        for xv, lb in zip(xticks, xlbls):
            px = float(self.tx(xv))
            if x0 - 1.0 <= px <= x1 + 1.0:
                self.els.append(
                    f'<line x1="{px:.2f}" y1="{y1:.2f}" x2="{px:.2f}" y2="{y1 + 3.4:.2f}" '
                    f'stroke="#2B3440" stroke-width="0.75"/>'
                )
                if lb:
                    self.els.append(
                        f'<text x="{px:.2f}" y="{y1 + 11.5:.2f}" text-anchor="middle" '
                        f'font-size="8.0" fill="#334155">{lb}</text>'
                    )

        # Y ticks & labels
        ylbls = ytick_labels if ytick_labels is not None else [f"{v:g}" for v in yticks]
        for yv, lb in zip(yticks, ylbls):
            py = float(self.ty(yv))
            if y0 - 1.0 <= py <= y1 + 1.0:
                self.els.append(
                    f'<line x1="{x0 - 3.4:.2f}" y1="{py:.2f}" x2="{x0:.2f}" y2="{py:.2f}" '
                    f'stroke="#2B3440" stroke-width="0.75"/>'
                )
                if lb:
                    self.els.append(
                        f'<text x="{x0 - 5.2:.2f}" y="{py + 2.8:.2f}" text-anchor="end" '
                        f'font-size="8.0" fill="#334155">{lb}</text>'
                    )

        if xlabel:
            self.els.append(
                f'<text x="{(x0 + x1) / 2:.2f}" y="{self.h - 2.5:.2f}" text-anchor="middle" '
                f'font-size="8.5" fill="#1E293B">{_fmt_svg_sub(xlabel)}</text>'
            )
        if ylabel:
            cy = (y0 + y1) / 2
            self.els.append(
                f'<text x="9.5" y="{cy:.2f}" text-anchor="middle" font-size="8.5" fill="#1E293B" '
                f'transform="rotate(-90 9.5 {cy:.2f})">{_fmt_svg_sub(ylabel)}</text>'
            )

    def polyline(
        self,
        xs: Sequence[float] | np.ndarray,
        ys: Sequence[float] | np.ndarray,
        color: str,
        sw: float = 1.35,
        dash: str = "",
        opacity: float = 1.0,
        clip_id: str = "",
        halo: bool = False,
    ) -> None:
        xs_a = np.asarray(xs, dtype=np.float64)
        ys_a = np.asarray(ys, dtype=np.float64)
        valid = np.isfinite(xs_a) & np.isfinite(ys_a)
        if not np.any(valid):
            return
        px = np.asarray(self.tx(xs_a[valid]))
        py = np.asarray(self.ty(ys_a[valid]))
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(px, py))
        clip_attr = f' clip-path="url(#{clip_id})"' if clip_id else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        op_attr = f' stroke-opacity="{opacity:.3f}"' if opacity < 0.999 else ""
        if halo:
            self.els.append(
                f'<polyline points="{pts}" fill="none" stroke="#FFFFFF" '
                f'stroke-width="{sw + 1.5:.2f}" stroke-linejoin="round" stroke-linecap="round"{clip_attr}/>'
            )
        self.els.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{sw:.2f}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr}{op_attr}{clip_attr}/>'
        )

    def ribbon(
        self,
        xs: Sequence[float] | np.ndarray,
        ylo: Sequence[float] | np.ndarray,
        yhi: Sequence[float] | np.ndarray,
        color: str,
        opacity: float = 0.16,
        clip_id: str = "",
    ) -> None:
        xs_a = np.asarray(xs, dtype=np.float64)
        lo_a = np.asarray(ylo, dtype=np.float64)
        hi_a = np.asarray(yhi, dtype=np.float64)
        valid = np.isfinite(xs_a) & np.isfinite(lo_a) & np.isfinite(hi_a)
        if np.sum(valid) < 2:
            return
        px = np.asarray(self.tx(xs_a[valid]))
        py_lo = np.asarray(self.ty(lo_a[valid]))
        py_hi = np.asarray(self.ty(hi_a[valid]))
        pts_top = [f"{x:.2f},{y:.2f}" for x, y in zip(px, py_hi)]
        pts_bot = [f"{x:.2f},{y:.2f}" for x, y in zip(px[::-1], py_lo[::-1])]
        clip_attr = f' clip-path="url(#{clip_id})"' if clip_id else ""
        self.els.append(
            f'<polygon points="{" ".join(pts_top + pts_bot)}" fill="{color}" '
            f'fill-opacity="{opacity:.3f}" stroke="none"{clip_attr}/>'
        )

    def vband(self, x_lo: float, x_hi: float, color: str, opacity: float = 0.14, clip_id: str = "") -> None:
        px0 = float(self.tx(x_lo))
        px1 = float(self.tx(x_hi))
        lx = min(px0, px1)
        w = abs(px1 - px0)
        clip_attr = f' clip-path="url(#{clip_id})"' if clip_id else ""
        self.els.append(
            f'<rect x="{lx:.2f}" y="{self.mt:.2f}" width="{w:.2f}" height="{self.ph:.2f}" '
            f'fill="{color}" fill-opacity="{opacity:.3f}"{clip_attr}/>'
        )

    def hband(self, y_lo: float, y_hi: float, color: str, opacity: float = 0.14, clip_id: str = "") -> None:
        py0 = float(self.ty(y_lo))
        py1 = float(self.ty(y_hi))
        ty = min(py0, py1)
        h = abs(py1 - py0)
        clip_attr = f' clip-path="url(#{clip_id})"' if clip_id else ""
        self.els.append(
            f'<rect x="{self.ml:.2f}" y="{ty:.2f}" width="{self.pw:.2f}" height="{h:.2f}" '
            f'fill="{color}" fill-opacity="{opacity:.3f}"{clip_attr}/>'
        )

    def vline(self, xv: float, color: str, sw: float = 0.9, dash: str = "3,2.5", opacity: float = 0.9) -> None:
        px = float(self.tx(xv))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.els.append(
            f'<line x1="{px:.2f}" y1="{self.mt:.2f}" x2="{px:.2f}" y2="{self.mt + self.ph:.2f}" '
            f'stroke="{color}" stroke-width="{sw:.2f}" stroke-opacity="{opacity:.2f}"{dash_attr}/>'
        )

    def hline(self, yv: float, color: str, sw: float = 0.9, dash: str = "3,2.5", opacity: float = 0.9) -> None:
        py = float(self.ty(yv))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.els.append(
            f'<line x1="{self.ml:.2f}" y1="{py:.2f}" x2="{self.ml + self.pw:.2f}" y2="{py:.2f}" '
            f'stroke="{color}" stroke-width="{sw:.2f}" stroke-opacity="{opacity:.2f}"{dash_attr}/>'
        )

    def scatter(
        self,
        xs: Sequence[float] | np.ndarray,
        ys: Sequence[float] | np.ndarray,
        color: str,
        r: float = 2.6,
        stroke: str = "#FFFFFF",
        sw: float = 0.6,
        opacity: float = 1.0,
        marker: str = "circle",
    ) -> None:
        for x, y in zip(xs, ys):
            px, py = float(self.tx(x)), float(self.ty(y))
            op = f' fill-opacity="{opacity:.2f}"' if opacity < 0.999 else ""
            if marker == "diamond":
                d = r * 1.25
                pts = f"{px:.2f},{py - d:.2f} {px + d:.2f},{py:.2f} {px:.2f},{py + d:.2f} {px - d:.2f},{py:.2f}"
                self.els.append(
                    f'<polygon points="{pts}" fill="{color}"{op} stroke="{stroke}" stroke-width="{sw:.2f}"/>'
                )
            elif marker == "square":
                d = r * 0.92
                self.els.append(
                    f'<rect x="{px - d:.2f}" y="{py - d:.2f}" width="{2 * d:.2f}" height="{2 * d:.2f}" '
                    f'fill="{color}"{op} stroke="{stroke}" stroke-width="{sw:.2f}"/>'
                )
            else:
                self.els.append(
                    f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{r:.2f}" fill="{color}"{op} '
                    f'stroke="{stroke}" stroke-width="{sw:.2f}"/>'
                )

    def to_svg(self) -> str:
        defs_block = f"<defs>{''.join(self.defs)}</defs>" if self.defs else ""
        return (
            f'<svg width="{self.w:.1f}" height="{self.h:.1f}" viewBox="0 0 {self.w:.1f} {self.h:.1f}">'
            f"{defs_block}{''.join(self.els)}</svg>"
        )
