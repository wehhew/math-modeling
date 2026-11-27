"""Render the Q1 v2.2 Phase 3 paper figures from verified local caches."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator

from src.common.preprocess_core import load_all_preprocessed
from src.q1.q1_core_v22 import reconstruct_v22
from src.q1.q1_reconstruct_all_v22 import resolve_q1_v22_out_dir


PALETTE = plt.get_cmap("inferno")(np.linspace(.25, .82, 6))
WL = np.unique(np.r_[np.linspace(343, 1022.5, 140),
                     np.arange(586, 593.01, .2), np.arange(762.5, 774.51, .2)])
Z_MAX = 5.1


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_surface(ax, native, display, tag, compact=False):
    wl = native["wavelengths"]
    basis = CubicSpline(wl, native["psi_basis"], axis=1)(WL)
    segment = native["segment_id"]
    broken_axis = display["t_plot_30s"]
    for sid, center in zip(native["segment_ids"], native["segment_mu_vecs"], strict=True):
        rows = segment == sid
        t = native["t_phys_seg"][rows]
        tq = np.unique(np.r_[np.linspace(t[0], t[-1], min(135, 2 * len(t))), t[-1]])
        coeff = PchipInterpolator(t, native["c_display"][rows], axis=0)(tq)
        z = np.log10(1 + np.maximum(CubicSpline(wl, center)(WL) + coeff @ basis, 1e-3))
        assert np.isfinite(z).all()
        x, y = np.meshgrid(tq + broken_axis[rows][0], WL, indexing="ij")
        ax.plot_surface(x, y, z, rcount=len(tq), ccount=len(WL), cmap="inferno",
                        vmin=0, vmax=Z_MAX, linewidth=0, antialiased=False)
    title = tag.replace("_", " · ")
    time_label = "Physical time (s)"
    if len(native["segment_ids"]) > 1:
        start = broken_axis[segment == 1][0]
        main_end = broken_axis[segment == 0][-1]
        gap = start - main_end
        boundary = (main_end + start) / 2
        y, z = np.meshgrid([WL[0], WL[-1]], [0, Z_MAX])
        ax.plot_surface(np.full_like(y, boundary), y, z, color="gray", alpha=.22, shade=False)
        if compact:
            title += "\nMain blow | Reblow"
        else:
            reblow_duration = native["t_phys_seg"][segment == 1][-1]
            title += f"\nMain blow {main_end:.1f} s | Display gap {gap:g} s | Reblow {reblow_duration:.1f} s"
            time_label = "Display time (s)"
    ax.set(xlim=(0, 860), ylim=(343, 1022.5), zlim=(0, Z_MAX))
    ax.set_title(title, fontsize=9 if compact else 12)
    ax.view_init(elev=28, azim=-128)
    ax.tick_params(labelsize=6 if compact else 9)
    if not compact:
        ax.set(xlabel=time_label, ylabel="Wavelength (nm)",
               zlabel="log10(1 + intensity)")


def surfaces(run, out, tags):
    mosaic = plt.figure(figsize=(16, 7.7), layout="constrained")
    for i, tag in enumerate(tags):
        with (np.load(run / "recon_native_npz" / f"{tag}_q1_v22.npz") as native,
              np.load(run / "recon_display_q1_npz" / f"{tag}_display.npz") as display):
            fig = plt.figure(figsize=(8, 6), layout="constrained")
            plot_surface(fig.add_subplot(projection="3d"), native, display, tag)
            save(fig, out, f"{tag}_surface")
            plot_surface(mosaic.add_subplot(2, 5, i + 1, projection="3d"), native, display, tag, compact=True)
    mosaic.suptitle("Reconstructed spectra across all ten heats\n"
                    "Axes: time (s), wavelength (nm), log10(1 + intensity)\n"
                    "Att05 and Att07: gray plane marks the 30 s display gap between main blow and reblow")
    save(mosaic, out, "q1_all10_surfaces")


def slices(run, out, heats):
    # Representative observed examples, selected by the largest absolute repair
    # in each mask; they are illustrative and do not estimate typical error.
    examples = {}
    for tag, heat in sorted(heats.items()):
        with np.load(run / "recon_native_npz" / f"{tag}_q1_v22.npz") as d:
            before = heat.spec_raw
            after = d["spec_recon"]
            delta = np.abs(after - before)
            masks = {
                "Blackout": d["is_blackout"][:, None],
                "Broadband flash": d["is_flash"][:, None],
                "Persistent bad pixel": d["col_bad_mask"][None, :] & d["good_frames"][:, None],
                "Transient spike": d["spike_mask"],
            }
            for label, mask in masks.items():
                if np.any(mask):
                    score = np.where(mask, delta, -1)
                    row, col = np.unravel_index(np.argmax(score), score.shape)
                    value = float(score[row, col])
                    if label not in examples or value > examples[label][0]:
                        examples[label] = (value, tag, row, col, d["wavelengths"], before[row].copy(), after[row].copy())
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), layout="constrained")
    for ax, (label, (_, tag, row, col, wl, before, after)) in zip(axes.flat, examples.items(), strict=True):
        part = slice(max(0, col - 22), col + 23) if "pixel" in label or "spike" in label else slice(None)
        ax.plot(wl[part], before[part], label="Observed", color=PALETTE[1])
        ax.plot(wl[part], after[part], label="Reconstructed", color=PALETTE[-1])
        ax.set(xlabel="Wavelength (nm)", ylabel="Intensity (counts)",
               title=f"{label} · {tag.split('_')[0]} · frame {row + 1}")
        ax.legend(frameon=False)
    fig.suptitle("Illustrative repairs: largest observed change within each anomaly mask")
    save(fig, out, "q1_four_anomaly_slices")


def benchmarks(run, out, heats):
    tag = "Att02_6B03206"
    res = reconstruct_v22(heats[tag])
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    for key, rank, label, color in [
        ("s_unwhite", "K_gd_unwhite", "Unwhitened (GD)", PALETTE[1]),
        ("s_white", "K_selected", "Column-whitened (selected)", PALETTE[-1]),
    ]:
        values = res[key][:120]
        ax.semilogy(np.arange(1, len(values) + 1), values / values[0], color=color, label=label)
        ax.axvline(res[rank], color=color, linestyle="--", alpha=.8)
    ax.set(xlabel="Singular-value index", ylabel="Singular value / leading singular value",
           title=f"Column-whitening rank comparison · {tag}")
    ax.legend(frameon=False)
    save(fig, out, "q1_whitening_scree")

    data = pd.read_csv(run / "q1_v22_blind_benchmark_comparison.csv")
    data.index = data["Method"].str.split("_", n=1).str[0]
    labels = ["Median + SG", "Hampel + spline", "Unwhitened GD-SVD", "2D B-spline", "v2.2 WLR-PCHIP-FBS"]
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.2), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ["Global_RMSE", "Clean_Denoise_RMSE", "Anomaly_Repair_RMSE"],
                                 ["All pixels", "Clean pixels", "Anomalous pixels"], strict=True):
        shown = data.loc[["M1", "M2", "M3", "M4", "M6"], metric]
        ax.barh(labels, shown, color=PALETTE[[0, 1, 2, 3, 5]])
        ax.axvline(data.loc["M5", metric], color="black", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="RMSE (counts)", xlim=(0, 1.07 * max(shown.max(), data.loc["M5", metric])))
    axes[0].invert_yaxis()
    fig.suptitle("Semi-synthetic blind benchmark (seed 2026) · dashed line: v2.1 reference")
    save(fig, out, "q1_blind_benchmark")


def main():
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
    print(f"Wrote 14 figures to {out}")


if __name__ == "__main__":
    main()
