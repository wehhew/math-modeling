# Q1 Phase 3 figures

From the repository root, run the Q1 v2.2 reconstruction and benchmark with the official ten-heat dataset. Point `APMCM_CACHE_DIR` at the input cache and pass the v2.2 output directory containing the native cache, display cache, and benchmark CSV. Matplotlib 3.11.2 was used for the checked-in figures.

```sh
python -m src.q1.q1_plot_phase3 --out-dir data/q1_v22_rerun --figure-dir results/q1_v22/figures
```

| Figure | Caption |
| --- | --- |
| `Att*_surface.png` and `q1_all10_surfaces.png` | Smoothed Q1 v2.2 emission spectra on a common calibrated wavelength grid. The height and color encode log10(1 + intensity in counts). The wavelength grid is denser around the Na and K peaks. Attachments 5 and 7 are labeled as main blow and reblow, and their individual titles show both physical segment durations. The translucent plane marks the 30-second display gap. |
| `q1_four_anomaly_slices.png` | Observed and reconstructed spectra for blackout, broadband flash, a persistent bad pixel, and a transient spike. Each panel shows the frame containing the largest absolute change under that anomaly mask. |
| `q1_whitening_scree.png` | Normalized singular values before and after column whitening for attachment 2. Dashed lines mark the respective rank estimates, with the whitened line at the rank used in v2.2. |
| `q1_blind_benchmark.png` | RMSE on all, clean, and anomalous pixels in the fixed-seed semi-synthetic test. Bars show four baselines and v2.2. Dashed lines indicate the v2.1 reference. |
