"""
Full 10-Heat Continuous Spectral Reconstruction & Dual-Mode Export (v2.2: WLR-PCHIP-FBS)

Consumes Layer-0 HeatPreprocessed objects (src.common.preprocess_core) and produces:
  1) results/q1_v22/q1_v22_all10_acceptance_table.csv      (C1-C7 verification gates, committed)
  2) results/q1_v22/q1_v22_downstream_q3_feasibility.csv  (6B/6C alignment & flue-gas corr, committed)
  3) results/q1_v22/recon_native_npz/{tag}_q1_v22.npz     (Native grid + modal bases, gitignored)
  4) results/q1_v22/recon_aligned_q3_npz/{tag}_aligned.npz (Q3 pulse-preserving COMMON_WL, gitignored)
  5) results/q1_v22/recon_display_q1_npz/{tag}_display.npz (Q1 3D smooth_display=True COMMON_WL, gitignored)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.common.preprocess_core import COMMON_WL, SEED_DEFAULT, load_all_preprocessed
    from src.q1.q1_core_v22 import evaluate_acceptance_criteria_v22, reconstruct_v22
except ImportError:
    _ROOT = Path(__file__).resolve().parents[2]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from src.common.preprocess_core import COMMON_WL, SEED_DEFAULT, load_all_preprocessed
    from src.q1.q1_core_v22 import evaluate_acceptance_criteria_v22, reconstruct_v22


def resolve_q1_v22_out_dir(out_dir_arg: Path | str | None = None) -> Path:
    """Use the explicit output path, then the v2.2 and legacy environment settings."""
    if out_dir_arg:
        return Path(out_dir_arg)
    env_out = os.environ.get("Q1_V22_OUT_DIR") or os.environ.get("Q1_OUT_DIR")
    if env_out:
        return Path(env_out)
    return Path(__file__).resolve().parents[2] / "results" / "q1_v22"


def run_all_heats_v22(out_dir: Path | str | None = None, verify_sha256: bool = True) -> tuple[bool, pd.DataFrame, pd.DataFrame]:
    out_path = resolve_q1_v22_out_dir(out_dir)
    native_dir = out_path / "recon_native_npz"
    align_dir = out_path / "recon_aligned_q3_npz"
    display_dir = out_path / "recon_display_q1_npz"
    for d in (out_path, native_dir, align_dir, display_dir):
        d.mkdir(parents=True, exist_ok=True)

    heats = load_all_preprocessed(verify_sha256=verify_sha256)
    dark_common_mask = (COMMON_WL >= 355.0) & (COMMON_WL <= 415.0)
    m_na = (COMMON_WL >= 584.0) & (COMMON_WL <= 594.0)
    m_k = (COMMON_WL >= 762.0) & (COMMON_WL <= 768.3)

    rows = []
    q3_rows = []
    t_start_all = time.perf_counter()

    for tag in sorted(heats.keys()):
        h = heats[tag]
        t0 = time.perf_counter()
        res = reconstruct_v22(h)
        acc = evaluate_acceptance_criteria_v22(h, res=res)
        det = res["anomalies"]

        # Dual-mode COMMON_WL evaluations (343.0 .. 1022.5 nm, strictly interior)
        spec_q3_raw = res["eval_row_aligned"](COMMON_WL, smooth_display=False)
        dark_q3 = np.median(spec_q3_raw[:, dark_common_mask], axis=1)
        spec_q3_net = np.maximum(spec_q3_raw - dark_q3[:, None], 0.0)

        spec_disp_raw = res["eval_row_aligned"](COMMON_WL, smooth_display=True)
        dark_disp = np.median(spec_disp_raw[:, dark_common_mask], axis=1)
        spec_disp_net = np.maximum(spec_disp_raw - dark_disp[:, None], 0.0)
        dt_elapsed = time.perf_counter() - t0

        # 1) Native-grid model cache
        np.savez_compressed(
            native_dir / f"{tag}_q1_v22.npz",
            wavelengths=h.wl_cal,
            wl_raw=h.wl_raw,
            t_phys_seg=h.t_phys_seg,
            t_plc_diag=h.t_plc_diag,
            segment_id=h.segment_id,
            seq=h.seq,
            spec_recon=res["spec_recon"].astype(np.float32),
            spec_display=res["spec_display"].astype(np.float32),
            mu_vec=res["mu_vec"],
            # mu_by_seg: segment_mu_vecs[i] is the mean for rows with segment_id == segment_ids[i].
            segment_ids=res["segment_ids"],
            segment_mu_vecs=res["segment_mu_vecs"],
            psi_basis=res["psi_basis"],
            c_full=res["c_full"],
            c_display=res["c_display"],
            sigma_col=res["sigma_col"],
            K_selected=np.int32(res["K_selected"]),
            dark_base=det["dark_base"],
            good_frames=det["good_frames"],
            is_blackout=det["is_blackout"],
            is_flash=det["is_flash"],
            col_bad_mask=det["col_bad_mask"],
            sat_narrow_mask=det["sat_narrow_mask"],
            spike_mask=det["spike_mask"],
        )

        # 2) Q3 pulse-preserving aligned cache (smooth_display=False)
        np.savez_compressed(
            align_dir / f"{tag}_aligned.npz",
            common_wl=COMMON_WL,
            spec_aligned_raw=spec_q3_raw.astype(np.float32),
            spec_aligned_net=spec_q3_net.astype(np.float32),
            dark_common=dark_q3.astype(np.float32),
            t_phys_seg=h.t_phys_seg,
            t_plc_diag=h.t_plc_diag,
            t_uncertainty_s=h.t_uncertainty_s,
            segment_id=h.segment_id,
            has_reblow=np.bool_(h.has_reblow),
            good_frames=det["good_frames"],
            frame_drop_mask=h.frame_drop_mask,
            implicit_drop_mask=h.implicit_drop_mask,
            gas_co2_flatline_mask=h.gas_co2_flatline_mask,
            gas_co_flatline_mask=h.gas_co_flatline_mask,
            gas_flatline_mask=h.gas_flatline_mask,
            o2=h.o2_raw,
            o2_seg=h.o2_seg,
            co2=h.co2_raw,
            co=h.co_raw,
            seq=h.seq,
        )

        # 3) Q1 3D visualization display cache (smooth_display=True)
        np.savez_compressed(
            display_dir / f"{tag}_display.npz",
            common_wl=COMMON_WL,
            spec_display_raw=spec_disp_raw.astype(np.float32),
            spec_display_net=spec_disp_net.astype(np.float32),
            dark_display=dark_disp.astype(np.float32),
            t_phys_seg=h.t_phys_seg,
            t_plot_30s=h.get_plot_time(30.0),
            segment_id=h.segment_id,
            has_reblow=np.bool_(h.has_reblow),
            seq=h.seq,
        )

        # Downstream Q3 feasibility check on primary segment
        ps = h.primary_slice
        raw_mean = h.spec_raw[ps].astype(np.float64).mean(axis=1)
        clean_mean = spec_q3_net[ps].astype(np.float64).mean(axis=1)
        co_pri = h.co_raw[ps]
        co2_pri = h.co2_raw[ps]
        late_med = np.median(spec_q3_net[ps][int(0.55 * len(co_pri)) :], axis=0)
        q3_rows.append(
            {
                "Tag": tag,
                "Group": h.group,
                "Aligned_DarkMed": round(float(np.median(spec_q3_net[:, dark_common_mask])), 2),
                "Na_Peak_nm": round(float(COMMON_WL[m_na][np.argmax(late_med[m_na])]), 2),
                "K_Peak_nm": round(float(COMMON_WL[m_k][np.argmax(late_med[m_k])]), 2),
                "Raw_CO_Spear": round(float(pd.Series(raw_mean).corr(pd.Series(co_pri), method="spearman")), 3),
                "Clean_CO_Spear": round(float(pd.Series(clean_mean).corr(pd.Series(co_pri), method="spearman")), 3),
                "Raw_CO2_Spear": round(float(pd.Series(raw_mean).corr(pd.Series(co2_pri), method="spearman")), 3),
                "Clean_CO2_Spear": round(float(pd.Series(clean_mean).corr(pd.Series(co2_pri), method="spearman")), 3),
            }
        )

        bad_wls = [round(float(w), 2) for w in h.wl_cal[det["col_bad_mask"]]]
        row = {
            "Tag": tag,
            "Group": h.group,
            "Rows_T": h.n_rows,
            "Phys_Dur_Pri_s": round(float(h.t_phys_seg[ps][-1]), 2),
            "Has_Reblow": h.has_reblow,
            "Alpha_h_Pri": det["alpha_h_by_seg"][0],
            "IQR_Up_Pri": det["iqr_up_by_seg"][0],
            "K_Unwhite_GD": res["K_gd_unwhite"],
            "K_White_GD_Raw": res["K_gd_white_raw"],
            "K_Selected": res["K_selected"],
            "BadCols_Cnt": int(det["col_bad_mask"].sum()),
            "Blackout_Frames": int(det["is_blackout"].sum()),
            "Flash_Frames": int(det["is_flash"].sum()),
            "GoodFrame_Ratio%": round(float(det["good_frames"].mean() * 100.0), 2),
            "NarrowSat_Frames": int(det["sat_narrow_mask"].any(axis=1).sum()),
            "NarrowSat_Pts": int(det["sat_narrow_mask"].sum()),
            "Spike_Pts": int(det["spike_mask"].sum()),
            **acc,
            "Time_s": round(dt_elapsed, 2),
            "BadCols_Sample_nm": str(bad_wls[:6]),
        }
        rows.append(row)
        status = "PASS" if acc["Overall_Pass"] else "FAIL"
        print(
            f"[{tag}] {status} in {dt_elapsed:.2f}s | a_h={row['Alpha_h_Pri']:.3f} | K={res['K_selected']:2d} | "
            f"BadC={row['BadCols_Cnt']:2d} BO={row['Blackout_Frames']:3d} FL={row['Flash_Frames']:2d} "
            f"NSatF={row['NarrowSat_Frames']:2d}({row['NarrowSat_Pts']:3d}pt) Good={row['GoodFrame_Ratio%']:5.1f}% | "
            f"Min={acc['Min_Intensity']:.1f} OffOv={acc['OffGrid_MaxOvershoot']:.1f}"
        )

    df_all = pd.DataFrame(rows)
    df_q3 = pd.DataFrame(q3_rows)
    df_all.to_csv(out_path / "q1_v22_all10_acceptance_table.csv", index=False, encoding="utf-8-sig")
    df_q3.to_csv(out_path / "q1_v22_downstream_q3_feasibility.csv", index=False, encoding="utf-8-sig")

    pass_cnt = int(df_all["Overall_Pass"].sum())
    total_s = time.perf_counter() - t_start_all
    print(f"\nAll 10 heats v2.2 reconstructed & verified in {total_s:.2f}s (seed={SEED_DEFAULT})")
    print(f"Overall Pass Count: {pass_cnt} / {len(df_all)}")
    return pass_cnt == len(df_all), df_all, df_q3


def main() -> int:
    parser = argparse.ArgumentParser(description="Q1 v2.2 Full 10-Heat Reconstruction & C1-C7 Gate Verification")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--verify", action="store_true", help="Exit non-zero if any gate fails")
    parser.add_argument("--no-sha256", action="store_true", help="Skip raw xlsb SHA-256 check")
    args = parser.parse_args()

    ok, _, _ = run_all_heats_v22(args.out_dir, verify_sha256=(not args.no_sha256))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
