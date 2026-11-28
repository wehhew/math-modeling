"""Render the Q1 v2.2 Phase 3 paper figures (300 DPI) from verified local caches."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator

from src.common.preprocess_core import load_all_preprocessed
from src.q1.q1_core_v22 import reconstruct_v22
from src.q1.q1_reconstruct_all_v22 import resolve_q1_v22_out_dir


DPI = 300
PALETTE = plt.get_cmap("inferno")(np.linspace(0.22, 0.84, 6))
WL = np.unique(
    np.r_[
        np.linspace(343.0, 1022.5, 180),
        np.arange(586.0, 593.01, 0.2),
        np.arange(762.5, 774.51, 0.2),
    ]
)
Z_MAX = 5.1
NORM_3D = Normalize(vmin=0.0, vmax=Z_MAX)


def save(fig, out: Path, name: str, pad_inches: float = 0.12) -> None:
    fig.savefig(out / f"{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


def _dense_time_grid(t: np.ndarray, c_disp_seg: np.ndarray) -> np.ndarray:
    """Build dense segment time grid preserving local extrema of leading display mode."""
    n_target = min(260, max(2 * len(t), 160))
    base = np.linspace(t[0], t[-1], n_target)
    if len(t) >= 3:
        c0 = c_disp_seg[:, 0]
        ext_mask = np.zeros(len(t), dtype=bool)
        ext_mask[0] = True
        ext_mask[-1] = True
        d_prev = c0[1:-1] - c0[:-2]
        d_next = c0[2:] - c0[1:-1]
        ext_mask[1:-1] = (d_prev * d_next) <= 0.0
        return np.unique(np.r_[base, t[ext_mask]])
    return np.unique(np.r_[base, t[-1]])


def plot_surface(ax, native, display, tag: str, compact: bool = False) -> None:
    wl = native["wavelengths"]
    basis = CubicSpline(wl, native["psi_basis"], axis=1)(WL)
    segment = native["segment_id"]
    broken_axis = display["t_plot_30s"]

    for sid, center in zip(native["segment_ids"], native["segment_mu_vecs"], strict=True):
        rows = segment == sid
        t = native["t_phys_seg"][rows]
        c_seg = native["c_display"][rows]
        tq = _dense_time_grid(t, c_seg)
        coeff = PchipInterpolator(t, c_seg, axis=0)(tq)
        z = np.log10(1.0 + np.maximum(CubicSpline(wl, center)(WL) + coeff @ basis, 1e-3))
        assert np.isfinite(z).all()
        x, y = np.meshgrid(tq + broken_axis[rows][0], WL, indexing="ij")
        ax.plot_surface(
            x,
            y,
            z,
            rcount=len(tq),
            ccount=len(WL),
            cmap="inferno",
            vmin=0.0,
            vmax=Z_MAX,
            linewidth=0,
            antialiased=False,
        )

    title = tag.replace("_", " · ")
    time_label = "Physical time (s)"
    has_reblow = len(native["segment_ids"]) > 1
    max_plot_t = float(broken_axis[-1])

    if has_reblow:
        start = float(broken_axis[segment == 1][0])
        main_end = float(broken_axis[segment == 0][-1])
        gap = start - main_end
        boundary = 0.5 * (main_end + start)
        y_sep, z_sep = np.meshgrid([WL[0], WL[-1]], [0.0, Z_MAX])
        ax.plot_surface(np.full_like(y_sep, boundary), y_sep, z_sep, color="gray", alpha=0.22, shade=False)
        if compact:
            title += "\nMain blow | Reblow"
        else:
            reblow_duration = float(native["t_phys_seg"][segment == 1][-1])
            title += f"\nMain blow {main_end:.1f} s | Display gap {gap:g} s | Reblow {reblow_duration:.1f} s"
            time_label = "Display time (s)"

    x_hi = 820.0 if (compact or has_reblow) else float(math.ceil(max_plot_t / 20.0) * 20.0)
    ax.set(xlim=(0.0, x_hi), ylim=(343.0, 1022.5), zlim=(0.0, Z_MAX))
    ax.set_title(title, fontsize=8.5 if compact else 11.5, pad=4 if compact else 8)
    ax.view_init(elev=28, azim=-128)
    ax.tick_params(labelsize=5.5 if compact else 8.5, pad=1 if compact else 2)

    if compact:
        ax.set_xlabel("Time (s)", fontsize=6.5, labelpad=-4)
        ax.set_ylabel("WL (nm)", fontsize=6.5, labelpad=-4)
        ax.set_zlabel("log10(1+I)", fontsize=6.5, labelpad=-3)
    else:
        ax.set_xlabel(time_label, fontsize=9.5, labelpad=4)
        ax.set_ylabel("Wavelength (nm)", fontsize=9.5, labelpad=4)
        ax.set_zlabel("log10(1 + I)", fontsize=9.5, labelpad=2)


def surfaces(run: Path, out: Path, tags: list[str]) -> None:
    sm = ScalarMappable(norm=NORM_3D, cmap="inferno")
    sm.set_array([])

    mosaic = plt.figure(figsize=(17.5, 8.3), layout="constrained")
    mosaic_axes = []
    for i, tag in enumerate(tags):
        with (
            np.load(run / "recon_native_npz" / f"{tag}_q1_v22.npz") as native,
            np.load(run / "recon_display_q1_npz" / f"{tag}_display.npz") as display,
        ):
            fig = plt.figure(figsize=(8.6, 6.2))
            fig.subplots_adjust(left=0.08, right=0.86, bottom=0.06, top=0.90)
            ax_single = fig.add_subplot(projection="3d")
            plot_surface(ax_single, native, display, tag, compact=False)
            cbar_s = fig.colorbar(sm, ax=ax_single, shrink=0.62, pad=0.07, aspect=22)
            cbar_s.set_label("log10(1 + intensity [counts])", fontsize=9)
            cbar_s.ax.tick_params(labelsize=8)
            save(fig, out, f"{tag}_surface", pad_inches=0.26)

            ax_m = mosaic.add_subplot(2, 5, i + 1, projection="3d")
            plot_surface(ax_m, native, display, tag, compact=True)
            mosaic_axes.append(ax_m)

    cbar_m = mosaic.colorbar(sm, ax=mosaic_axes, shrink=0.72, pad=0.02, aspect=28)
    cbar_m.set_label("log10(1 + intensity [counts])", fontsize=9.5)
    cbar_m.ax.tick_params(labelsize=8)
    mosaic.suptitle(
        "Reconstructed continuous 3D flame spectra across all ten heats (raw 16-bit ADC counts)\n"
        "Att05 & Att07: translucent gray plane marks the 30 s display gap between main blow and reblow",
        fontsize=11.5,
    )
    save(mosaic, out, "q1_all10_surfaces", pad_inches=0.25)


def slices(run: Path, out: Path, heats: dict) -> None:
    """Select clear, physically representative observed-vs-reconstructed anomaly slices."""
    examples = {}
    for tag, heat in sorted(heats.items()):
        with np.load(run / "recon_native_npz" / f"{tag}_q1_v22.npz") as d:
            before = heat.spec_raw.astype(np.float64)
            after = d["spec_recon"].astype(np.float64)
            delta = np.abs(after - before)
            active_flame = (after.max(axis=1) >= 25000.0)[:, None]
            masks = {
                "Blackout": d["is_blackout"][:, None] & active_flame,
                "Persistent bad pixel": d["col_bad_mask"][None, :] & d["good_frames"][:, None],
                "Transient spike": d["spike_mask"],
                "Broadband flash": d["is_flash"][:, None] & active_flame,
            }
            for label, mask in masks.items():
                if np.any(mask):
                    score = np.where(mask, delta, -1.0)
                    row, col = np.unravel_index(np.argmax(score), score.shape)
                    value = float(score[row, col])
                    if label not in examples or value > examples[label][0]:
                        seq_no = int(heat.seq[row])
                        t_val = float(heat.t_phys_seg[row])
                        examples[label] = (
                            value,
                            tag,
                            int(row),
                            int(col),
                            seq_no,
                            t_val,
                            d["wavelengths"].copy(),
                            before[row].copy(),
                            after[row].copy(),
                        )

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.6), layout="constrained")
    panel_order = ["Blackout", "Persistent bad pixel", "Transient spike", "Broadband flash"]
    for ax, label in zip(axes.flat, panel_order, strict=True):
        _, tag, row, col, seq_no, t_val, wl, before, after = examples[label]
        is_zoom = ("pixel" in label) or ("spike" in label)
        part = slice(max(0, col - 22), min(len(wl), col + 23)) if is_zoom else slice(None)
        ax.plot(wl[part], before[part], label="Observed (raw)", color=PALETTE[1], linewidth=1.35)
        ax.plot(wl[part], after[part], label="Reconstructed (v2.2)", color=PALETTE[-1], linewidth=1.45)
        if not is_zoom:
            j_hot = int(np.argmin(np.abs(wl - 383.3)))
            if before[j_hot] - after[j_hot] > 500.0:
                ax.annotate(
                    "383.3 nm hot px",
                    xy=(wl[j_hot], before[j_hot]),
                    xytext=(wl[j_hot] + 28.0, before[j_hot] + 5500.0),
                    fontsize=7.5,
                    color=PALETTE[1],
                    arrowprops=dict(arrowstyle="->", color=PALETTE[1], lw=0.8),
                )
        ax.set(
            xlabel="Wavelength (nm)",
            ylabel="Intensity (ADC counts)",
            title=f"{label} · {tag.split('_')[0]} · Seq #{seq_no} (t = {t_val:.1f} s)",
        )
        ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle(
        "Representative anomaly repairs across four physical defect classes (active-blow frames)",
        fontsize=11.5,
    )
    save(fig, out, "q1_four_anomaly_slices")


def benchmarks(run: Path, out: Path, heats: dict) -> None:
    tag = "Att02_6B03206"
    res = reconstruct_v22(heats[tag])
    su = res["s_unwhite"]
    sw = res["s_white"]
    k_unw = int(res["K_gd_unwhite"])
    k_sel = int(res["K_selected"])

    # Recompute exact normalized thresholds shown in q1_core_v22
    tg = len(su)
    w_dim = len(heats[tag].wl_cal)
    beta = min(tg, w_dim) / float(max(tg, w_dim))
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    tau_unw_norm = float(omega * np.median(su) / su[0])

    lam_b = math.sqrt(2.0 * (beta + 1.0) + (8.0 * beta) / ((beta + 1.0) + math.sqrt(beta ** 2 + 14.0 * beta + 1.0)))
    mp_upper_ratio = lam_b / (1.0 + math.sqrt(beta))
    k_lo, k_hi = 30, 90
    _, intercept = np.polyfit(np.arange(k_lo, k_hi, dtype=np.float64), sw[k_lo:k_hi], 1)
    tau_wh_norm = float(mp_upper_ratio * max(float(intercept), float(sw[k_lo])) / sw[0])

    n_show = min(200, len(su))
    idx_sv = np.arange(1, n_show + 1)
    fig, ax = plt.subplots(figsize=(7.8, 4.6), layout="constrained")
    ax.semilogy(idx_sv, su[:n_show] / su[0], color=PALETTE[1], linewidth=1.6, label=f"Unwhitened SVD (median GD -> K = {k_unw})")
    ax.semilogy(idx_sv, sw[:n_show] / sw[0], color=PALETTE[-1], linewidth=1.6, label=f"Column-whitened SVD (ScreeNOT -> K = {k_sel})")
    ax.axhline(tau_unw_norm, color=PALETTE[1], linestyle=":", alpha=0.75, linewidth=1.1, label="Unwhitened GD threshold")
    ax.axhline(tau_wh_norm, color=PALETTE[-1], linestyle=":", alpha=0.85, linewidth=1.1, label="Whitened upper-bulk threshold")
    ax.axvline(k_unw, color=PALETTE[1], linestyle="--", alpha=0.85, linewidth=1.2)
    ax.axvline(k_sel, color=PALETTE[-1], linestyle="--", alpha=0.90, linewidth=1.2)
    ax.text(k_sel + 2.5, 0.18, f"K = {k_sel}", color=PALETTE[-1], fontsize=9, fontweight="bold")
    ax.text(k_unw + 2.5, 0.0032, f"K = {k_unw}", color=PALETTE[1], fontsize=9, fontweight="bold")
    ax.set(
        xlabel="Singular-value index k",
        ylabel=r"Normalized singular value $\sigma_k / \sigma_1$",
        title=f"Column-whitening & ScreeNOT rank selection · {tag.replace('_', ' · ')}",
        xlim=(0, n_show),
    )
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    save(fig, out, "q1_whitening_scree")

    data = pd.read_csv(run / "q1_v22_blind_benchmark_comparison.csv")
    data.index = data["Method"].str.split("_", n=1).str[0]
    labels = ["Median + SG", "Hampel + spline", "Unwhitened GD-SVD", "2D B-spline", "v2.2 WLR-PCHIP-FBS"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), sharey=True, layout="constrained")
    for ax, metric, title in zip(
        axes,
        ["Global_RMSE", "Clean_Denoise_RMSE", "Anomaly_Repair_RMSE"],
        ["All pixels", "Clean pixels", "Anomalous pixels"],
        strict=True,
    ):
        shown = data.loc[["M1", "M2", "M3", "M4", "M6"], metric]
        v21_val = float(data.loc["M5", metric])
        max_v = float(max(shown.max(), v21_val))
        bars = ax.barh(labels, shown, color=PALETTE[[0, 1, 2, 3, 5]], height=0.62)
        ax.axvline(v21_val, color="black", linestyle="--", linewidth=1.1, zorder=2)
        for bar, val in zip(bars, shown):
            ax.text(
                float(val) + 0.02 * max_v,
                bar.get_y() + bar.get_height() / 2.0,
                f"{float(val):.1f}",
                va="center",
                ha="left",
                fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
                zorder=4,
            )
        ax.set(title=title, xlabel="RMSE (ADC counts)", xlim=(0.0, 1.24 * max_v))
    axes[0].invert_yaxis()
    fig.suptitle(
        "Semi-synthetic blind benchmark (seed = 2026) · black dashed line: v2.1 reference",
        fontsize=11.5,
    )
    save(fig, out, "q1_blind_benchmark")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, help="Q1 v2.2 results and caches")
    parser.add_argument("--figure-dir", type=Path, help="Figure output path")
    args = parser.parse_args()
    run = resolve_q1_v22_out_dir(args.out_dir)
    out = args.figure_dir or run / "figures"
    heats = load_all_preprocessed()
    if len(heats) != 10:
        raise ValueError("Phase 3 requires the ten official heats.")
    out.mkdir(parents=True, exist_ok=True)
    surfaces(run, out, sorted(heats))
    slices(run, out, heats)
    benchmarks(run, out, heats)
    print(f"Wrote 14 figures (DPI={DPI}) to {out}")


if __name__ == "__main__":
    main()
