"""
Data Contract & Deterministic Synthetic Benchmark Suite for Question 3.

Loads the 10 aligned converter heats from Q1 v2.2 output caches, falls back
lazily to Layer-0 + Q1 v2.2 reconstruction when available, or generates a
deterministic 10-heat synthetic converter suite for offline CI validation.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from src.q3 import COMMON_WL_EXPECTED, EXPECTED_TAGS, SEED_DEFAULT


@dataclass(frozen=True)
class Q3HeatData:
    """Immutable aligned dual-modal data contract for a single converter heat."""

    tag: str
    heat_no: str
    group: str
    n_rows: int
    seq: np.ndarray
    common_wl: np.ndarray
    spec_aligned_raw: np.ndarray
    spec_aligned_net: np.ndarray
    dark_common: np.ndarray
    t_phys_seg: np.ndarray
    t_plc_diag: np.ndarray
    t_uncertainty_s: np.ndarray
    segment_id: np.ndarray
    has_reblow: bool
    good_frames: np.ndarray
    frame_drop_mask: np.ndarray
    implicit_drop_mask: np.ndarray
    gas_co2_flatline_mask: np.ndarray
    gas_co_flatline_mask: np.ndarray
    gas_flatline_mask: np.ndarray
    o2: np.ndarray
    o2_seg: np.ndarray
    co2: np.ndarray
    co: np.ndarray


def _parse_tag(tag: str) -> tuple[str, str]:
    parts = tag.split("_", 1)
    heat_no = parts[1] if len(parts) == 2 else tag
    group = heat_no[:2]
    return heat_no, group


def _validate_q3_heats(heats: Sequence[Q3HeatData], expect_all_ten: bool = True) -> None:
    if expect_all_ten:
        if len(heats) != 10:
            raise ValueError(f"Expected 10 heats, got {len(heats)}")
        tags = [h.tag for h in heats]
        if tags != EXPECTED_TAGS:
            raise ValueError(f"Heat tags mismatch: got {tags}, expected {EXPECTED_TAGS}")

    for h in heats:
        if h.common_wl.shape != COMMON_WL_EXPECTED.shape or not np.allclose(
            h.common_wl, COMMON_WL_EXPECTED, atol=1e-6, rtol=0.0
        ):
            raise ValueError(f"{h.tag}: common_wl does not match COMMON_WL_EXPECTED")

        n = h.n_rows
        if h.spec_aligned_raw.shape != (n, 1360) or h.spec_aligned_net.shape != (n, 1360):
            raise ValueError(f"{h.tag}: unexpected spectral shape {h.spec_aligned_net.shape}")

        vec_fields = (
            h.seq,
            h.dark_common,
            h.t_phys_seg,
            h.t_plc_diag,
            h.t_uncertainty_s,
            h.segment_id,
            h.good_frames,
            h.frame_drop_mask,
            h.implicit_drop_mask,
            h.gas_co2_flatline_mask,
            h.gas_co_flatline_mask,
            h.gas_flatline_mask,
            h.o2,
            h.o2_seg,
            h.co2,
            h.co,
        )
        for arr in vec_fields:
            if arr.shape != (n,):
                raise ValueError(f"{h.tag}: expected 1D length {n}, got {arr.shape}")

        for seg in np.unique(h.segment_id):
            t_seg = h.t_phys_seg[h.segment_id == seg]
            if len(t_seg) >= 2:
                min_dt = float(np.min(np.diff(t_seg)))
                if min_dt < 0.5 - 1e-9:
                    raise ValueError(
                        f"{h.tag} seg={int(seg)}: min(diff(t_phys_seg))={min_dt:.6f} < 0.5"
                    )

        if h.tag == "Att01_6B03205":
            co_max = float(np.max(h.co))
            co2_max = float(np.max(h.co2))
            if co_max <= 50.0 or co2_max <= 20.0:
                raise ValueError(
                    f"Att01_6B03205 gas assertion failed: co_max={co_max:.2f}, co2_max={co2_max:.2f}"
                )


def _load_from_npz_dir(aligned_dir: Path) -> list[Q3HeatData]:
    heats: list[Q3HeatData] = []
    for tag in EXPECTED_TAGS:
        fpath = aligned_dir / f"{tag}_aligned.npz"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing aligned Q3 cache: {fpath}")
        heat_no, group = _parse_tag(tag)
        with np.load(fpath, allow_pickle=False) as d:
            t_phys = np.asarray(d["t_phys_seg"], dtype=np.float64)
            heats.append(
                Q3HeatData(
                    tag=tag,
                    heat_no=heat_no,
                    group=group,
                    n_rows=int(t_phys.shape[0]),
                    seq=np.asarray(d["seq"], dtype=np.int32),
                    common_wl=np.asarray(d["common_wl"], dtype=np.float64),
                    spec_aligned_raw=np.asarray(d["spec_aligned_raw"], dtype=np.float32),
                    spec_aligned_net=np.asarray(d["spec_aligned_net"], dtype=np.float32),
                    dark_common=np.asarray(d["dark_common"], dtype=np.float32),
                    t_phys_seg=t_phys,
                    t_plc_diag=np.asarray(d["t_plc_diag"], dtype=np.float64),
                    t_uncertainty_s=np.asarray(d["t_uncertainty_s"], dtype=np.float64),
                    segment_id=np.asarray(d["segment_id"], dtype=np.int8),
                    has_reblow=bool(np.asarray(d["has_reblow"]).item()),
                    good_frames=np.asarray(d["good_frames"], dtype=bool),
                    frame_drop_mask=np.asarray(d["frame_drop_mask"], dtype=bool),
                    implicit_drop_mask=np.asarray(d["implicit_drop_mask"], dtype=bool),
                    gas_co2_flatline_mask=np.asarray(d["gas_co2_flatline_mask"], dtype=bool),
                    gas_co_flatline_mask=np.asarray(d["gas_co_flatline_mask"], dtype=bool),
                    gas_flatline_mask=np.asarray(d["gas_flatline_mask"], dtype=bool),
                    o2=np.asarray(d["o2"], dtype=np.float64),
                    o2_seg=np.asarray(d["o2_seg"], dtype=np.float64),
                    co2=np.asarray(d["co2"], dtype=np.float64),
                    co=np.asarray(d["co"], dtype=np.float64),
                )
            )
    _validate_q3_heats(heats, expect_all_ten=True)
    return heats


def _try_lazy_reconstruct_from_q1() -> list[Q3HeatData] | None:
    try:
        pre = importlib.import_module("src.common.preprocess_core")
        q1 = importlib.import_module("src.q1.q1_core_v22")
    except Exception:
        return None

    try:
        raw_heats = pre.load_all_preprocessed(verify_sha256=False)
    except Exception:
        return None

    dark_mask = (COMMON_WL_EXPECTED >= 355.0) & (COMMON_WL_EXPECTED <= 415.0)
    heats: list[Q3HeatData] = []
    for tag in EXPECTED_TAGS:
        if tag not in raw_heats:
            return None
        h = raw_heats[tag]
        res = q1.reconstruct_v22(h)
        det = res["anomalies"]
        spec_raw = res["eval_row_aligned"](COMMON_WL_EXPECTED, smooth_display=False)
        dark_q3 = np.median(spec_raw[:, dark_mask], axis=1)
        spec_net = np.maximum(spec_raw - dark_q3[:, None], 0.0)
        heat_no, group = _parse_tag(tag)
        heats.append(
            Q3HeatData(
                tag=tag,
                heat_no=heat_no,
                group=group,
                n_rows=int(h.n_rows),
                seq=np.asarray(h.seq, dtype=np.int32),
                common_wl=COMMON_WL_EXPECTED.copy(),
                spec_aligned_raw=np.asarray(spec_raw, dtype=np.float32),
                spec_aligned_net=np.asarray(spec_net, dtype=np.float32),
                dark_common=np.asarray(dark_q3, dtype=np.float32),
                t_phys_seg=np.asarray(h.t_phys_seg, dtype=np.float64),
                t_plc_diag=np.asarray(h.t_plc_diag, dtype=np.float64),
                t_uncertainty_s=np.asarray(h.t_uncertainty_s, dtype=np.float64),
                segment_id=np.asarray(h.segment_id, dtype=np.int8),
                has_reblow=bool(h.has_reblow),
                good_frames=np.asarray(det["good_frames"], dtype=bool),
                frame_drop_mask=np.asarray(h.frame_drop_mask, dtype=bool),
                implicit_drop_mask=np.asarray(h.implicit_drop_mask, dtype=bool),
                gas_co2_flatline_mask=np.asarray(h.gas_co2_flatline_mask, dtype=bool),
                gas_co_flatline_mask=np.asarray(h.gas_co_flatline_mask, dtype=bool),
                gas_flatline_mask=np.asarray(h.gas_flatline_mask, dtype=bool),
                o2=np.asarray(h.o2_raw, dtype=np.float64),
                o2_seg=np.asarray(h.o2_seg, dtype=np.float64),
                co2=np.asarray(h.co2_raw, dtype=np.float64),
                co=np.asarray(h.co_raw, dtype=np.float64),
            )
        )
    _validate_q3_heats(heats, expect_all_ten=True)
    return heats


def _simulate_fopdt_gas(
    t: np.ndarray,
    u_bath: np.ndarray,
    q_o2: np.ndarray,
    tau_inst: float,
    v_eff: float,
    q_base: float,
    t_m: float,
) -> np.ndarray:
    """Forward causal advection + first-order mixing lag for synthetic flue gas."""
    tau_adv = tau_inst + v_eff / (q_base + np.maximum(q_o2, 0.2))
    t_em = t - tau_adv
    u_adv = np.interp(t_em, t, u_bath, left=float(u_bath[0]), right=float(u_bath[-1]))
    y = np.empty_like(u_adv, dtype=np.float64)
    y[0] = u_adv[0]
    for i in range(1, len(t)):
        dt = max(float(t[i] - t[i - 1]), 0.5)
        alpha = 1.0 - float(np.exp(-dt / max(t_m, 0.2)))
        y[i] = y[i - 1] + alpha * (u_adv[i] - y[i - 1])
    return y


def make_synthetic_q3_heats(seed: int = SEED_DEFAULT, n_heats: int = 10) -> list[Q3HeatData]:
    """
    Generate deterministic 10-heat synthetic converter suite for offline testing.

    Models 4 6B (slow-Si) and 6 6C (early-C) heats with integral-FOPDT delayed
    flue gas, Att06 ~0.35x optical attenuation & flicker, Att05/Att07 low-carbon
    reblow segments (segment_id == 1), and gas sensor flatline masks.
    """
    if not (1 <= n_heats <= len(EXPECTED_TAGS)):
        raise ValueError(f"n_heats must be in [1, {len(EXPECTED_TAGS)}], got {n_heats}")

    rng = np.random.default_rng(seed)
    wl = COMMON_WL_EXPECTED.copy()

    # Fixed true plant FOPDT delay parameters for synthetic ground truth
    tau_inst_true = 11.0
    v_eff_true = 82.0
    q_base_true = 0.30
    t_m_true = 5.0

    # Spectral basis templates across COMMON_WL (343.0 .. 1022.5 nm)
    b_blue = np.exp(-0.5 * ((wl - 410.0) / 55.0) ** 2)
    b_green = np.exp(-0.5 * ((wl - 550.0) / 55.0) ** 2)
    b_red = np.exp(-0.5 * ((wl - 635.0) / 65.0) ** 2)
    b_nir = np.exp(-0.5 * ((wl - 835.0) / 85.0) ** 2)
    b_ir = np.exp(-0.5 * ((wl - 950.0) / 80.0) ** 2)
    na_line = np.exp(-0.5 * ((wl - 589.294) / 0.70) ** 2)
    k1_line = np.exp(-0.5 * ((wl - 766.490) / 0.75) ** 2)
    k2_line = 0.72 * np.exp(-0.5 * ((wl - 769.896) / 0.75) ** 2)

    heats: list[Q3HeatData] = []
    for idx in range(n_heats):
        tag = EXPECTED_TAGS[idx]
        heat_no, group = _parse_tag(tag)
        is_6c = group == "6C"
        has_reblow = tag in ("Att05_6C02057", "Att07_6C02059")

        t_pri_len = int(rng.integers(1320, 1460))
        t_pri = 0.5 * np.arange(t_pri_len, dtype=np.float64)
        t_end_pri = float(t_pri[-1])

        # Oxygen-lance flow schedule: low early flow (~2.4 m^3/s), ramp to ~4.85 m^3/s
        t_ramp = float(rng.uniform(78.0, 96.0))
        q_early = float(rng.uniform(2.30, 2.55))
        q_main = float(rng.uniform(4.70, 5.15))
        q_o2_pri = q_early + (q_main - q_early) / (1.0 + np.exp(-(t_pri - t_ramp) / 14.0))
        o2_seg_pri = np.zeros(t_pri_len, dtype=np.float64)
        o2_seg_pri[1:] = np.cumsum(0.5 * 0.5 * (q_o2_pri[:-1] + q_o2_pri[1:]))

        # Bath decarburization dynamics: 6B has delayed Si-burn (~140s), 6C ignites early (~95s)
        t_ign = float(rng.uniform(88.0, 112.0) if is_6c else rng.uniform(130.0, 160.0))
        t_dec = float(rng.uniform(545.0, 595.0))
        co_amp = float(rng.uniform(45.0, 52.0) if is_6c else rng.uniform(53.0, 62.0))
        co2_amp = float(rng.uniform(19.5, 22.5) if is_6c else rng.uniform(21.5, 24.8))
        # Ensure Att01 meets co_max > 50 and co2_max > 20 comfortably
        if tag == "Att01_6B03205":
            co_amp = 58.0
            co2_amp = 22.8

        # Smooth physical decarburization curves in bath time
        sig_ign = 1.0 / (1.0 + np.exp(-(t_pri - t_ign) / 22.0))
        sig_mid = 1.0 / (1.0 + np.exp(-(t_pri - (t_ign + 45.0)) / 32.0))
        sig_end = 1.0 - 0.18 / (1.0 + np.exp(-(t_pri - t_dec) / 28.0))
        # Per-heat oscillation so B1_ElapsedTime_Dummy cannot match S2_Ignition_Transition
        wobble = 1.0 + float(rng.uniform(-0.08, 0.08)) * np.sin(
            2.0 * np.pi * (t_pri - t_ign) / float(rng.uniform(190.0, 260.0))
        )

        u_co_pri = np.clip(co_amp * sig_mid * sig_end * wobble, 0.0, 75.0)
        co2_peak = co2_amp * np.exp(-0.5 * ((t_pri - (t_ign + 18.0)) / 65.0) ** 2)
        co2_plateau = (0.58 * co2_amp) * sig_ign * (0.92 + 0.08 * np.cos(t_pri / 90.0))
        u_co2_pri = np.clip(co2_peak + co2_plateau, 0.05, 32.0)

        # Delayed flue-gas measurements via true integral-FOPDT
        co_pri = np.clip(
            _simulate_fopdt_gas(
                t_pri, u_co_pri, q_o2_pri, tau_inst_true, v_eff_true, q_base_true, t_m_true
            )
            + rng.normal(0.0, 0.25, size=t_pri_len),
            0.0,
            80.0,
        )
        co2_pri = np.clip(
            _simulate_fopdt_gas(
                t_pri, u_co2_pri, q_o2_pri, tau_inst_true, v_eff_true, q_base_true, t_m_true
            )
            + rng.normal(0.0, 0.15, size=t_pri_len),
            0.0,
            35.0,
        )

        # Instantaneous bath-aligned flame spectrum (scale factor gamma_h)
        gamma_h = 0.35 if tag == "Att06_6C02058" else float(rng.uniform(0.85, 1.25))
        u_co_n = u_co_pri / 55.0
        u_co2_n = u_co2_pri / 22.0
        heat_load = 0.25 + 0.85 * u_co_n + 0.65 * u_co2_n

        # 6B vs 6C distinct spectral signature in NIR/red ratio and K1/Na strength
        nir_factor = 0.85 if not is_6c else 0.42
        k_factor = 1.05 if not is_6c else 1.48
        na_factor = 0.90 if not is_6c else 1.25

        w_blue = (1200.0 * (0.15 + 0.85 * u_co2_n) + 300.0 * u_co_n)[:, None]
        w_green = (2400.0 * (0.20 + 0.90 * u_co2_n + 0.35 * u_co_n))[:, None]
        w_red = (5600.0 * (0.25 + 0.75 * u_co_n + 0.55 * u_co2_n))[:, None]
        w_nir = (4800.0 * nir_factor * (0.22 + 0.95 * u_co_n + 0.25 * u_co2_n))[:, None]
        w_ir = (3600.0 * (0.20 + 0.85 * u_co_n + 0.20 * u_co2_n))[:, None]
        w_na = (6500.0 * na_factor * (0.15 + 0.95 * u_co_n + 0.40 * u_co2_n))[:, None]
        w_k = (7200.0 * k_factor * (0.18 + 0.90 * u_co_n + 0.35 * u_co2_n))[:, None]

        spec_pri = (
            w_blue * b_blue[None, :]
            + w_green * b_green[None, :]
            + w_red * b_red[None, :]
            + w_nir * b_nir[None, :]
            + w_ir * b_ir[None, :]
            + w_na * na_line[None, :]
            + w_k * (k1_line + k2_line)[None, :]
        )
        # Apply global scale and multiplicative optical attenuation / flicker
        att_t = np.ones(t_pri_len, dtype=np.float64)
        good_pri = np.ones(t_pri_len, dtype=bool)
        if tag == "Att06_6C02058":
            # Heavy slag-foaming & flicker occlusion (~25% deep dips, ~0.35x base)
            flicker = np.ones(t_pri_len, dtype=np.float64)
            dip_starts = rng.integers(30, t_pri_len - 25, size=24)
            for ds in dip_starts:
                dur = int(rng.integers(6, 16))
                flicker[ds : ds + dur] *= float(rng.uniform(0.14, 0.38))
                good_pri[ds : ds + dur] = False
            att_t = gamma_h * flicker
        else:
            # Mild random dips (<5%)
            dip_starts = rng.integers(40, t_pri_len - 15, size=4)
            for ds in dip_starts:
                flicker_val = float(rng.uniform(0.20, 0.40))
                att_t[ds : ds + 6] *= flicker_val
                good_pri[ds : ds + 6] = False
            att_t = gamma_h * att_t

        spec_pri_net = np.maximum(
            spec_pri * att_t[:, None] + rng.normal(0.0, 22.0, size=spec_pri.shape),
            0.0,
        )

        # Flatline masks on primary segment
        flat_co2_pri = np.zeros(t_pri_len, dtype=bool)
        flat_co_pri = np.zeros(t_pri_len, dtype=bool)
        if idx % 2 == 1:
            f_start = int(rng.integers(260, 420))
            f_len = 16
            co2_pri[f_start : f_start + f_len] = co2_pri[f_start]
            co_pri[f_start : f_start + f_len] = co_pri[f_start]
            flat_co2_pri[f_start : f_start + f_len] = True
            flat_co_pri[f_start : f_start + f_len] = True
        flat_pri = flat_co2_pri | flat_co_pri

        if has_reblow:
            t_reb_len = 80 if tag == "Att07_6C02059" else 40
            t_reb = 0.5 * np.arange(t_reb_len, dtype=np.float64)
            q_reb = 2.75
            o2_seg_reb = q_reb * t_reb
            o2_reb = o2_seg_pri[-1] + 35.0 + o2_seg_reb
            co_reb = np.clip(0.35 + rng.normal(0.0, 0.08, size=t_reb_len), 0.0, 2.0)
            co2_reb = np.clip(0.30 + rng.normal(0.0, 0.06, size=t_reb_len), 0.0, 2.0)
            # Reblow flame intensity is weak (< 0.16x peak primary blow)
            spec_reb_net = np.maximum(
                gamma_h * 0.12 * (
                    2200.0 * b_red[None, :]
                    + 1800.0 * b_nir[None, :]
                    + 1500.0 * na_line[None, :]
                    + 1400.0 * k1_line[None, :]
                )
                + rng.normal(0.0, 18.0, size=(t_reb_len, len(wl))),
                0.0,
            )
            t_all = np.concatenate([t_pri, t_reb])
            seg_id = np.concatenate([np.zeros(t_pri_len, dtype=np.int8), np.ones(t_reb_len, dtype=np.int8)])
            o2_all = np.concatenate([o2_seg_pri, o2_reb])
            o2_seg_all = np.concatenate([o2_seg_pri, o2_seg_reb])
            co2_all = np.concatenate([co2_pri, co2_reb])
            co_all = np.concatenate([co_pri, co_reb])
            spec_net_all = np.vstack([spec_pri_net, spec_reb_net])
            good_all = np.concatenate([good_pri, np.ones(t_reb_len, dtype=bool)])
            flat_co2_all = np.concatenate([flat_co2_pri, np.zeros(t_reb_len, dtype=bool)])
            flat_co_all = np.concatenate([flat_co_pri, np.zeros(t_reb_len, dtype=bool)])
            flat_all = np.concatenate([flat_pri, np.zeros(t_reb_len, dtype=bool)])
            t_plc = np.concatenate([t_pri, t_end_pri + 45.0 + t_reb])
        else:
            t_all = t_pri
            seg_id = np.zeros(t_pri_len, dtype=np.int8)
            o2_all = o2_seg_pri
            o2_seg_all = o2_seg_pri
            co2_all = co2_pri
            co_all = co_pri
            spec_net_all = spec_pri_net
            good_all = good_pri
            flat_co2_all = flat_co2_pri
            flat_co_all = flat_co_pri
            flat_all = flat_pri
            t_plc = t_pri.copy()

        n_rows = len(t_all)
        dark_common = np.full(n_rows, 410.0, dtype=np.float32)
        spec_raw_all = spec_net_all + dark_common[:, None]

        heats.append(
            Q3HeatData(
                tag=tag,
                heat_no=heat_no,
                group=group,
                n_rows=n_rows,
                seq=np.arange(1, n_rows + 1, dtype=np.int32),
                common_wl=wl.copy(),
                spec_aligned_raw=spec_raw_all.astype(np.float32),
                spec_aligned_net=spec_net_all.astype(np.float32),
                dark_common=dark_common,
                t_phys_seg=t_all,
                t_plc_diag=t_plc,
                t_uncertainty_s=np.zeros(n_rows, dtype=np.float64),
                segment_id=seg_id,
                has_reblow=has_reblow,
                good_frames=good_all,
                frame_drop_mask=np.zeros(n_rows, dtype=bool),
                implicit_drop_mask=np.zeros(n_rows, dtype=bool),
                gas_co2_flatline_mask=flat_co2_all,
                gas_co_flatline_mask=flat_co_all,
                gas_flatline_mask=flat_all,
                o2=o2_all,
                o2_seg=o2_seg_all,
                co2=co2_all,
                co=co_all,
            )
        )

    _validate_q3_heats(heats, expect_all_ten=(n_heats == 10))
    return heats


def load_all_q3_heats(
    aligned_dir: Path | str | None = None,
    allow_synthetic_fallback: bool = False,
    seed: int = SEED_DEFAULT,
) -> list[Q3HeatData]:
    """
    Load all 10 aligned Q3 heats from cache directory or lazy fallback.

    Resolution order:
      1) Explicit `aligned_dir` argument or `APMCM_Q3_ALIGNED_DIR` env var
      2) `<repo_root>/results/q1_v22/recon_aligned_q3_npz`
      3) Lazy Layer-0 + Q1 v2.2 reconstruction if modules & raw data exist
      4) Deterministic synthetic 10-heat suite if `allow_synthetic_fallback=True`
    """
    if aligned_dir is not None:
        target_dir = Path(aligned_dir)
    else:
        env_dir = os.environ.get("APMCM_Q3_ALIGNED_DIR")
        if env_dir:
            target_dir = Path(env_dir)
        else:
            repo_root = Path(__file__).resolve().parents[2]
            target_dir = repo_root / "results" / "q1_v22" / "recon_aligned_q3_npz"

    if target_dir.is_dir() and all(
        (target_dir / f"{tag}_aligned.npz").is_file() for tag in EXPECTED_TAGS
    ):
        return _load_from_npz_dir(target_dir)

    lazy_heats = _try_lazy_reconstruct_from_q1()
    if lazy_heats is not None:
        return lazy_heats

    if allow_synthetic_fallback:
        return make_synthetic_q3_heats(seed=seed, n_heats=10)

    raise FileNotFoundError(
        f"Aligned Q3 caches not found in '{target_dir}' and raw fallback unavailable "
        "(pass allow_synthetic_fallback=True for synthetic CI mode)."
    )
