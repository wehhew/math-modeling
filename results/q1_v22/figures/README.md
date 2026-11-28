# Q1 Phase 3 figures

From the repository root, run the Q1 v2.2 reconstruction and benchmark with the official ten-heat dataset (including the official fixed Attachment 1). Point `APMCM_CACHE_DIR` at the input `.npz` cache directory and pass the v2.2 output directory containing the native cache, display cache, and benchmark CSV. Figures are exported at **300 DPI**.

> **Unit note**: Raw spectral measurements in Attachments 1–10 are unsigned 16-bit USB4000 spectrometer ADC counts (`0–65535`, labeled as `Light intensity (W/cm²)` in Table 1 of the problem statement).

```sh
python -m src.q1.q1_plot_phase3 --out-dir results/q1_v22 --figure-dir results/q1_v22/figures
```

| Figure | Caption |
| --- | --- |
| `Att*_surface.png` and `q1_all10_surfaces.png` | Smoothed Q1 v2.2 continuous 3D emission spectra on a calibrated wavelength grid (300 DPI, `inferno` colormap with colorbar encoding `log10(1 + intensity [counts])`). Dense time grids preserve local extrema and wavelength grids are refined (`0.2 nm`) across the Na (`589 nm`) and K (`766.5, 769.9 nm`) doublets. Attachments 5 and 7 separate main blow and reblow across a 30-second display gap marked by a translucent gray plane. |
| `q1_four_anomaly_slices.png` | Representative observed vs. reconstructed active-blow spectra across four physical defect classes: blackout, persistent bad pixel, transient cosmic-ray spike, and detector-swamped broadband flash (`>600` saturated columns). Smooth high-temperature flame crests (`<=600` saturated columns) are retained and restored above `65535` via right-censored subspace projection rather than discarded. |
| `q1_whitening_scree.png` | Normalized singular-value spectra before and after per-column noise whitening on `Att02_6B03206`, showing both horizontal cutoff thresholds and selected ranks (`K = 99` unwhitened median GD vs. `K = 15` whitened upper-bulk ScreeNOT). |
| `q1_blind_benchmark.png` | Semi-synthetic blind benchmark (`seed = 2026`) RMSE across all, clean, and anomalous pixels with exact bar value labels; `v2.2 WLR-PCHIP-FBS` outperforms `v2.1` (dashed line) and all four baselines across all three panels. |
