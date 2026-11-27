"""
Strictly Prefix-Causal (F_t), Scale-Invariant Spectral Feature Extractor for Q3.

All features at time step k depend ONLY on rows 0..k of the aligned spectrum
and elapsed segment time t_phys_seg. Never uses future frames, O2 flow, or
heat group IDs. Immune to global optical attenuation gamma_h and Att06 flicker.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.q3 import SEED_DEFAULT
from src.q3.data_contract import Q3HeatData

CONTINUUM_BANDS_NM: tuple[tuple[str, float, float], ...] = (
    ("uv_blue", 360.0, 440.0),
    ("blue_cyan", 440.0, 520.0),
    ("green", 520.0, 582.0),
    ("red", 596.0, 660.0),
    ("deep_red", 660.0, 755.0),
    ("nir", 780.0, 890.0),
    ("ir", 890.0, 1010.0),
)

EMA_TAUS_S: tuple[float, ...] = (8.0, 20.0, 50.0)
RTD_TAUS_S: tuple[float, ...] = (15.0, 35.0, 60.0)


@dataclass(frozen=True)
class CausalFeatureBundle:
    """Strictly prefix-causal feature matrix and auxiliary causal state tracks."""

    X_spec: np.ndarray
    feature_names: tuple[str, ...]
    clean_weight: np.ndarray
    rel_envelope: np.ndarray
    t_seg: np.ndarray
    segment_id: np.ndarray


def _band_means(spec_pos: np.ndarray, wl: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute raw per-frame continuum and atomic-line band means (shape (T, ...))."""
    cont_cols = []
    for _, lo, hi in CONTINUUM_BANDS_NM:
        m = (wl >= lo) & (wl <= hi)
        cont_cols.append(np.mean(spec_pos[:, m], axis=1))
    cont = np.column_stack(cont_cols)

    m_na = (wl >= 588.0) & (wl <= 590.5)
    m_na_sh = ((wl >= 582.0) & (wl <= 586.5)) | ((wl >= 592.5) & (wl <= 597.0))
    m_k = (wl >= 765.0) & (wl <= 771.5)
    m_k_sh = ((wl >= 756.0) & (wl <= 762.5)) | ((wl >= 774.0) & (wl <= 780.5))
    m_k1 = (wl >= 765.2) & (wl <= 767.8)
    m_k2 = (wl >= 768.6) & (wl <= 771.2)

    lines = {
        "na_line": np.mean(spec_pos[:, m_na], axis=1),
        "na_sh": np.mean(spec_pos[:, m_na_sh], axis=1),
        "k_line": np.mean(spec_pos[:, m_k], axis=1),
        "k_sh": np.mean(spec_pos[:, m_k_sh], axis=1),
        "k1": np.mean(spec_pos[:, m_k1], axis=1),
        "k2": np.mean(spec_pos[:, m_k2], axis=1),
    }
    return cont, lines


def _weighted_causal_ema(
    signals: np.ndarray,
    weights: np.ndarray,
    t_phys_seg: np.ndarray,
    segment_id: np.ndarray,
    tau_s: float,
) -> np.ndarray:
    """Compute strictly causal reliability-weighted EMA per segment on irregular dt."""
    n, d = signals.shape
    out = np.empty((n, d), dtype=np.float64)
    num = np.zeros(d, dtype=np.float64)
    den = 0.0

    for k in range(n):
        wk = float(weights[k])
        if k == 0 or segment_id[k] != segment_id[k - 1]:
            num = wk * signals[k]
            den = wk
        else:
            dt = max(float(t_phys_seg[k] - t_phys_seg[k - 1]), 0.5)
            decay = float(np.exp(-dt / tau_s))
            alpha = 1.0 - decay
            num = decay * num + alpha * wk * signals[k]
            den = decay * den + alpha * wk
        out[k] = num / max(den, 1e-12)
    return out


def _causal_gamma2_rtd(
    signals: np.ndarray,
    t_phys_seg: np.ndarray,
    segment_id: np.ndarray,
    tau_rtd_s: float,
) -> np.ndarray:
    """Compute strictly causal 2-stage equal-time-constant Gamma RTD cascade."""
    n, d = signals.shape
    out = np.empty((n, d), dtype=np.float64)
    tau_stage = 0.5 * tau_rtd_s
    z1 = np.zeros(d, dtype=np.float64)
    z2 = np.zeros(d, dtype=np.float64)

    for k in range(n):
        if k == 0 or segment_id[k] != segment_id[k - 1]:
            z1 = signals[k].copy()
            z2 = signals[k].copy()
        else:
            dt = max(float(t_phys_seg[k] - t_phys_seg[k - 1]), 0.5)
            dec = float(np.exp(-dt / tau_stage))
            alpha = 1.0 - dec
            z1 = dec * z1 + alpha * signals[k]
            z2 = dec * z2 + alpha * z1
        out[k] = z2
    return out


def _compute_scale_invariant_state(
    cont_sm: np.ndarray,
    lines_sm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Derive gamma_h-invariant band shares, Planck two-color ratios, and NIST EWs
    from clean-smoothed band intensities.
    """
    b_sum = np.sum(cont_sm, axis=1, keepdims=True) + 50.0
    shares = cont_sm / b_sum

    b_blue = cont_sm[:, 0]
    b_green = cont_sm[:, 2]
    b_red = cont_sm[:, 3]
    b_nir = cont_sm[:, 5]
    b_ir = cont_sm[:, 6]

    planck = np.column_stack(
        [
            np.log((b_nir + 40.0) / (b_red + 40.0)),
            np.log((b_ir + 40.0) / (b_green + 40.0)),
            np.log((b_red + 40.0) / (b_blue + 40.0)),
        ]
    )

    na_l, na_c = lines_sm[:, 0], lines_sm[:, 1]
    k_l, k_c = lines_sm[:, 2], lines_sm[:, 3]
    k1_l, k2_l = lines_sm[:, 4], lines_sm[:, 5]

    ew_na = (na_l - na_c) / (na_c + 40.0)
    ew_k = (k_l - k_c) / (k_c + 40.0)
    log_na_c = np.log((na_l + 40.0) / (na_c + 40.0))
    log_k_c = np.log((k_l + 40.0) / (k_c + 40.0))
    k1_net = np.maximum(k1_l - k_c, 0.0)
    k2_net = np.maximum(k2_l - k_c, 0.0)
    k1_k2_doublet = np.log((k1_net + 25.0) / (k2_net + 25.0))
    na_k_ratio = np.log((na_l + 40.0) / (k_l + 40.0))

    atomic = np.column_stack(
        [ew_na, ew_k, log_na_c, log_k_c, k1_k2_doublet, na_k_ratio]
    )
    return shares, planck, atomic


def extract_prefix_causal_features(
    spec_net: np.ndarray,
    common_wl: np.ndarray,
    t_phys_seg: np.ndarray,
    segment_id: np.ndarray,
) -> CausalFeatureBundle:
    """
    Extract strictly prefix-causal (F_t), gamma_h-scale-invariant spectral features.

    Row k of the returned CausalFeatureBundle depends solely on rows 0..k.
    Never exposes raw un-normalized energy log(E_tot) or unbounded linear cv12.
    """
    spec_pos = np.maximum(np.asarray(spec_net, dtype=np.float64), 0.0)
    wl = np.asarray(common_wl, dtype=np.float64)
    t_arr = np.asarray(t_phys_seg, dtype=np.float64)
    seg_arr = np.asarray(segment_id, dtype=np.int8)

    n = spec_pos.shape[0]
    if n == 0:
        raise ValueError("spec_net must contain at least 1 frame")

    # 1. Per-segment causal asymmetric upper-envelope tracker & heat-prefix r_env
    e_raw = np.mean(spec_pos, axis=1)
    e_env = np.empty(n, dtype=np.float64)
    r_env = np.empty(n, dtype=np.float64)
    clean_weight = np.empty(n, dtype=np.float64)

    run_max_env = 800.0
    for k in range(n):
        if k == 0 or seg_arr[k] != seg_arr[k - 1]:
            e_env[k] = e_raw[k]
        else:
            dt = max(float(t_arr[k] - t_arr[k - 1]), 0.5)
            tau_env = 6.0 if e_raw[k] >= e_env[k - 1] else 45.0
            alpha_env = 1.0 - float(np.exp(-dt / tau_env))
            e_env[k] = e_env[k - 1] + alpha_env * (e_raw[k] - e_env[k - 1])
        run_max_env = max(run_max_env, e_env[k])
        r_env[k] = e_env[k] / run_max_env
        clean_weight[k] = float(np.clip(e_raw[k] / (e_env[k] + 200.0), 0.10, 1.0))

    # 2. Raw continuum & atomic bands stacked for causal weighted EMA
    cont_raw, lines_dict = _band_means(spec_pos, wl)
    lines_raw = np.column_stack(
        [
            lines_dict["na_line"],
            lines_dict["na_sh"],
            lines_dict["k_line"],
            lines_dict["k_sh"],
            lines_dict["k1"],
            lines_dict["k2"],
        ]
    )
    all_raw = np.hstack([cont_raw, lines_raw])
    n_cont = cont_raw.shape[1]

    feat_blocks: list[np.ndarray] = []
    feat_names: list[str] = []

    shares_by_tau: dict[float, np.ndarray] = {}
    planck_by_tau: dict[float, np.ndarray] = {}
    atomic_by_tau: dict[float, np.ndarray] = {}

    for tau_s in EMA_TAUS_S:
        sm = _weighted_causal_ema(all_raw, clean_weight, t_arr, seg_arr, tau_s=tau_s)
        shares, planck, atomic = _compute_scale_invariant_state(sm[:, :n_cont], sm[:, n_cont:])
        shares_by_tau[tau_s] = shares
        planck_by_tau[tau_s] = planck
        atomic_by_tau[tau_s] = atomic

        tag_t = int(tau_s)
        feat_blocks.append(shares)
        feat_names.extend([f"share_{b_name}_tau{tag_t}" for b_name, _, _ in CONTINUUM_BANDS_NM])

        feat_blocks.append(planck)
        feat_names.extend(
            [
                f"planck_nir_red_tau{tag_t}",
                f"planck_ir_green_tau{tag_t}",
                f"planck_red_blue_tau{tag_t}",
            ]
        )

        feat_blocks.append(atomic)
        feat_names.extend(
            [
                f"ew_na_tau{tag_t}",
                f"ew_k_tau{tag_t}",
                f"log_na_cont_tau{tag_t}",
                f"log_k_cont_tau{tag_t}",
                f"k1_k2_doublet_tau{tag_t}",
                f"log_na_k_tau{tag_t}",
            ]
        )

    # 3. Multi-horizon causal dynamics (differences between fast/mid/slow clean states)
    dshare_20_50 = shares_by_tau[20.0] - shares_by_tau[50.0]
    dshare_8_20 = shares_by_tau[8.0] - shares_by_tau[20.0]
    dplanck_8_50 = planck_by_tau[8.0] - planck_by_tau[50.0]
    datomic_8_50 = atomic_by_tau[8.0] - atomic_by_tau[50.0]

    feat_blocks.extend([dshare_20_50, dshare_8_20, dplanck_8_50, datomic_8_50])
    feat_names.extend([f"dshare_{b_name}_20m50" for b_name, _, _ in CONTINUUM_BANDS_NM])
    feat_names.extend([f"dshare_{b_name}_8m20" for b_name, _, _ in CONTINUUM_BANDS_NM])
    feat_names.extend(["dplanck_nir_red_8m50", "dplanck_ir_green_8m50", "dplanck_red_blue_8m50"])
    feat_names.extend(
        [
            "dew_na_8m50",
            "dew_k_8m50",
            "dlog_na_cont_8m50",
            "dlog_k_cont_8m50",
            "dk1_k2_8m50",
            "dlog_na_k_8m50",
        ]
    )

    # 4. Bounded scale-invariant envelope & occlusion indicators
    trans_inst = e_raw / (e_env + 200.0)
    env_block = np.column_stack(
        [
            r_env,
            np.log(np.maximum(r_env, 1e-4)),
            clean_weight,
            np.clip(trans_inst, 0.0, 2.0),
        ]
    )
    feat_blocks.append(env_block)
    feat_names.extend(["rel_envelope", "log_rel_envelope", "clean_weight", "transmittance_inst"])

    # 5. Causal 2-stage Gamma RTD cascade features for forward sensor-nowcast mode
    rtd_base = np.column_stack(
        [
            shares_by_tau[8.0],
            planck_by_tau[8.0],
            atomic_by_tau[8.0][:, :4],
            r_env,
        ]
    )
    rtd_base_names = (
        [f"share_{b_name}" for b_name, _, _ in CONTINUUM_BANDS_NM]
        + ["planck_nir_red", "planck_ir_green", "planck_red_blue"]
        + ["ew_na", "ew_k", "log_na_cont", "log_k_cont", "rel_envelope"]
    )
    for tau_rtd in RTD_TAUS_S:
        rtd_feat = _causal_gamma2_rtd(rtd_base, t_arr, seg_arr, tau_rtd_s=tau_rtd)
        feat_blocks.append(rtd_feat)
        tag_r = int(tau_rtd)
        feat_names.extend([f"rtd{tag_r}_{nm}" for nm in rtd_base_names])

    x_spec = np.hstack(feat_blocks).astype(np.float64, copy=False)
    return CausalFeatureBundle(
        X_spec=x_spec,
        feature_names=tuple(feat_names),
        clean_weight=clean_weight,
        rel_envelope=r_env,
        t_seg=t_arr.copy(),
        segment_id=seg_arr.copy(),
    )


def extract_heat_causal_features(heat: Q3HeatData) -> CausalFeatureBundle:
    """Convenience wrapper extracting strictly prefix-causal features for one Q3HeatData."""
    return extract_prefix_causal_features(
        spec_net=heat.spec_aligned_net,
        common_wl=heat.common_wl,
        t_phys_seg=heat.t_phys_seg,
        segment_id=heat.segment_id,
    )


def verify_prefix_causality(
    heat: Q3HeatData,
    n_cuts: int = 20,
    seed: int = SEED_DEFAULT,
) -> dict:
    """
    Empirically verify F_t prefix causality across random prefix truncations [:k+1].

    Returns dict with `max_abs_diff`, `n_cuts`, and `passed` (max_abs_diff < 1e-12).
    """
    full = extract_heat_causal_features(heat)
    n = heat.n_rows
    rng = np.random.default_rng(seed)

    if n <= n_cuts:
        cuts = np.arange(n, dtype=np.int64)
    else:
        pool = np.arange(n, dtype=np.int64)
        chosen = rng.choice(pool, size=max(n_cuts - 2, 1), replace=False)
        cuts = np.unique(np.concatenate([chosen, np.array([0, n - 1], dtype=np.int64)]))
        if len(cuts) > n_cuts:
            cuts = cuts[:n_cuts]

    max_diff = 0.0
    for k in cuts:
        end = int(k) + 1
        sub = extract_prefix_causal_features(
            spec_net=heat.spec_aligned_net[:end],
            common_wl=heat.common_wl,
            t_phys_seg=heat.t_phys_seg[:end],
            segment_id=heat.segment_id[:end],
        )
        d_x = float(np.max(np.abs(sub.X_spec - full.X_spec[:end])))
        d_w = float(np.max(np.abs(sub.clean_weight - full.clean_weight[:end])))
        d_r = float(np.max(np.abs(sub.rel_envelope - full.rel_envelope[:end])))
        max_diff = max(max_diff, d_x, d_w, d_r)

    return {
        "tag": heat.tag,
        "n_cuts": int(len(cuts)),
        "max_abs_diff": float(max_diff),
        "passed": bool(max_diff < 1e-12),
    }
