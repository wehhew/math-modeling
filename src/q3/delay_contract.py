"""
Dynamic Integral-FOPDT Delay Alignment & Right-Censoring Contract for Q3.

Provides leak-free fold-level delay identification, optional external Q2
contract loading, bath-aligned target interpolation with strict right-censoring
on the unobservable end-of-blow tail, and JSON contract export.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from src.q3.data_contract import Q3HeatData

VALID_DELAY_MODES = ("dynamic_fopdt", "fixed_lag", "no_lag")


@dataclass(frozen=True)
class Q2DelayParams:
    """Physical integral-FOPDT flue-gas transport delay parameters."""

    tau_inst: float
    V_eff: float
    Q_base: float
    T_m: float
    source: str

    def tau_eff_at_flow(self, q_o2: np.ndarray | float) -> np.ndarray:
        """Return effective delay tau(Q_O2) = tau_inst + V_eff/(Q_base + Q_O2) + 0.693*T_m."""
        q_arr = np.maximum(np.asarray(q_o2, dtype=np.float64), 0.0)
        denom = max(float(self.Q_base), 0.0) + q_arr
        denom = np.maximum(denom, 1e-9)
        tau = float(self.tau_inst) + float(self.V_eff) / denom + 0.693 * max(float(self.T_m), 0.0)
        return np.asarray(tau, dtype=np.float64)


@dataclass(frozen=True)
class AlignedTargetPack:
    """Bath-aligned gas targets and validity / right-censoring masks for one heat."""

    tau_s: np.ndarray
    q_o2_smooth: np.ndarray
    y_co_aligned: np.ndarray
    y_co2_aligned: np.ndarray
    observable_mask: np.ndarray
    right_censored_mask: np.ndarray
    train_valid_mask: np.ndarray


def _estimate_smooth_q_o2(t_phys_seg: np.ndarray, o2_seg: np.ndarray, segment_id: np.ndarray) -> np.ndarray:
    """Estimate smooth non-negative O2 lance flow rate per segment for target alignment."""
    n = len(t_phys_seg)
    q_out = np.zeros(n, dtype=np.float64)
    sigma_t = 12.0

    for seg in np.unique(segment_id):
        mask = segment_id == seg
        idx = np.where(mask)[0]
        t_s = t_phys_seg[idx]
        o_s = o2_seg[idx]
        if len(t_s) < 2:
            q_out[idx] = 2.4
            continue

        # Local Gaussian-weighted linear slope handles stepped PLC O2 and irregular dt
        dt_mat = t_s[:, None] - t_s[None, :]
        w_mat = np.exp(-0.5 * (dt_mat / sigma_t) ** 2)
        w_sum = np.sum(w_mat, axis=1)
        t_bar = (w_mat @ t_s) / np.maximum(w_sum, 1e-12)
        o_bar = (w_mat @ o_s) / np.maximum(w_sum, 1e-12)
        dt_c = t_s[None, :] - t_bar[:, None]
        do_c = o_s[None, :] - o_bar[:, None]
        num = np.sum(w_mat * dt_c * do_c, axis=1)
        den = np.sum(w_mat * (dt_c ** 2), axis=1)
        q_seg = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 2.4)
        q_out[idx] = np.clip(q_seg, 0.2, 12.0)

    return q_out


def load_external_q2_contract(contract_path: Path | str | None = None) -> dict | None:
    """Load an external Q2->Q3 delay contract JSON if present and physically valid."""
    candidates: list[Path] = []
    if contract_path is not None:
        candidates.append(Path(contract_path))
    else:
        env_path = os.environ.get("APMCM_Q2_CONTRACT_JSON")
        if env_path:
            candidates.append(Path(env_path))
        repo_root = Path(__file__).resolve().parents[2]
        candidates.append(repo_root / "results" / "q2_v20" / "q2_delay_q3_contract.json")
        candidates.append(repo_root / "results" / "q2" / "q2_delay_q3_contract.json")

    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            payload = json.loads(cand.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(payload, dict):
            v_eff = payload.get("V_eff")
            has_folds = isinstance(payload.get("fold_params"), dict) and len(payload["fold_params"]) > 0
            if (v_eff is not None and float(v_eff) > 0.0) or has_folds:
                return payload
    return None


def _params_from_dict(d: dict, source: str) -> Q2DelayParams | None:
    try:
        tau_inst = float(d["tau_inst"])
        v_eff = float(d["V_eff"])
        q_base = float(d.get("Q_base", 0.0))
        t_m = float(d.get("T_m", 0.0))
    except Exception:
        return None
    if v_eff <= 0.0 or q_base < 0.0 or t_m < 0.0:
        return None
    return Q2DelayParams(
        tau_inst=tau_inst,
        V_eff=v_eff,
        Q_base=q_base,
        T_m=t_m,
        source=source,
    )


def _prepare_delay_fit_series(heat: Q3HeatData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare coarsened 2.0s primary-segment optical drive and C_tot for fast FOPDT fitting."""
    m0 = heat.segment_id == 0
    t = heat.t_phys_seg[m0]
    o2 = heat.o2_seg[m0]
    q_o2 = _estimate_smooth_q_o2(t, o2, np.zeros(len(t), dtype=np.int8))
    wl = heat.common_wl
    band_mask = (wl >= 520.0) & (wl <= 900.0)
    e_raw = np.mean(np.maximum(heat.spec_aligned_net[m0][:, band_mask].astype(np.float64), 0.0), axis=1)

    # Causal asymmetric envelope to suppress Att06 flicker during fold fitting
    e_env = np.empty_like(e_raw)
    e_env[0] = e_raw[0]
    for i in range(1, len(t)):
        dt = max(float(t[i] - t[i - 1]), 0.5)
        tau = 6.0 if e_raw[i] >= e_env[i - 1] else 35.0
        a = 1.0 - float(np.exp(-dt / tau))
        e_env[i] = e_env[i - 1] + a * (e_raw[i] - e_env[i - 1])

    scale_e = max(float(np.percentile(e_env, 95)), 1.0)
    drive = e_env / scale_e
    c_tot = heat.co2[m0] + heat.co[m0]
    scale_c = max(float(np.percentile(c_tot, 95)), 1.0)
    c_norm = c_tot / scale_c
    flat = heat.gas_flatline_mask[m0]

    # Resample onto 2.0 s grid up to 340 s for fast, clean ignition-edge delay fitting
    t_max = min(float(t[-1]), 340.0)
    t_grid = np.arange(0.0, t_max + 1e-9, 2.0, dtype=np.float64)
    q_grid = np.interp(t_grid, t, q_o2)
    d_grid = np.interp(t_grid, t, drive)
    c_grid = np.interp(t_grid, t, c_norm)
    valid_grid = (np.interp(t_grid, t, flat.astype(np.float64)) < 0.5) & (t_grid >= 25.0) & (t_grid <= 300.0)
    return t_grid, q_grid, d_grid, c_grid, valid_grid


def fit_fold_delay_params(
    train_heats: Sequence[Q3HeatData],
    mode: str = "dynamic_fopdt",
    external_contract: dict | None = None,
    held_out_tag: str | None = None,
) -> Q2DelayParams:
    """
    Fit integral-FOPDT delay parameters strictly on `train_heats` (never test heat).

    Supports optional external Q2 contract reuse (`external_contract`) and three modes:
    `dynamic_fopdt`, `fixed_lag`, and `no_lag`.
    """
    if mode not in VALID_DELAY_MODES:
        raise ValueError(f"Unsupported delay mode '{mode}'; expected one of {VALID_DELAY_MODES}")

    if mode == "no_lag":
        return Q2DelayParams(tau_inst=0.0, V_eff=1e-6, Q_base=0.0, T_m=0.0, source="no_lag")

    if external_contract is not None:
        fold_map = external_contract.get("fold_params")
        if held_out_tag and isinstance(fold_map, dict) and held_out_tag in fold_map:
            p = _params_from_dict(fold_map[held_out_tag], source=f"external_q2_fold:{held_out_tag}")
            if p is not None:
                if mode == "fixed_lag":
                    med_tau = float(p.tau_eff_at_flow(4.5))
                    return Q2DelayParams(tau_inst=med_tau, V_eff=1e-6, Q_base=0.0, T_m=0.0, source="external_q2_fixed")
                return p
        p_top = _params_from_dict(external_contract, source="external_q2_top")
        if p_top is not None:
            if mode == "fixed_lag":
                med_tau = float(p_top.tau_eff_at_flow(4.5))
                return Q2DelayParams(tau_inst=med_tau, V_eff=1e-6, Q_base=0.0, T_m=0.0, source="external_q2_fixed")
            return p_top

    if len(train_heats) == 0:
        raise ValueError("train_heats must be non-empty when fitting delay params")

    series = [_prepare_delay_fit_series(h) for h in train_heats]

    def _objective(theta: np.ndarray) -> float:
        tau_inst, v_eff, q_base, t_m = (float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]))
        if v_eff <= 5.0 or tau_inst < 2.0 or q_base < 0.0 or t_m < 0.5:
            return 1e6
        tau_24 = tau_inst + v_eff / (q_base + 2.4) + 0.693 * t_m
        tau_474 = tau_inst + v_eff / (q_base + 4.74) + 0.693 * t_m
        if not (35.0 <= tau_24 <= 48.5 and 28.0 <= tau_474 <= 40.5):
            pen = 0.0
            if tau_24 < 35.0:
                pen += (35.0 - tau_24) ** 2
            elif tau_24 > 48.5:
                pen += (tau_24 - 48.5) ** 2
            if tau_474 < 28.0:
                pen += (28.0 - tau_474) ** 2
            elif tau_474 > 40.5:
                pen += (tau_474 - 40.5) ** 2
            return 100.0 + 50.0 * pen

        dt = 2.0
        alpha = 1.0 - float(np.exp(-dt / max(t_m, 0.2)))
        err_sum = 0.0
        for t_grid, q_grid, d_grid, c_grid, valid in series:
            tau_adv = tau_inst + v_eff / (q_base + q_grid)
            d_shift = np.interp(t_grid - tau_adv, t_grid, d_grid, left=0.0, right=float(d_grid[-1]))
            y = np.empty_like(d_shift)
            y[0] = d_shift[0]
            for k in range(1, len(d_shift)):
                y[k] = y[k - 1] + alpha * (d_shift[k] - y[k - 1])
            if np.any(valid):
                err_sum += float(np.mean((y[valid] - c_grid[valid]) ** 2))

        reg = 2e-4 * (
            (tau_inst - 12.0) ** 2
            + ((v_eff - 85.0) / 10.0) ** 2
            + (q_base - 0.35) ** 2
            + (t_m - 6.0) ** 2
        )
        return err_sum / len(series) + reg

    init = np.array([12.0, 84.0, 0.35, 6.0], dtype=np.float64)
    res = minimize(_objective, init, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-2, "fatol": 1e-4})
    ti, ve, qb, tm = (float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3]))

    # Enforce hard physical bounds in case optimizer stops near boundary
    qb = max(qb, 0.0)
    tm = max(tm, 0.5)
    ve = max(ve, 10.0)
    ti = max(ti, 2.0)
    p_fit = Q2DelayParams(tau_inst=ti, V_eff=ve, Q_base=qb, T_m=tm, source="train_fold_integral_fopdt")

    tau_24 = float(p_fit.tau_eff_at_flow(2.4))
    tau_474 = float(p_fit.tau_eff_at_flow(4.74))
    if not (35.0 <= tau_24 <= 48.5 and 28.0 <= tau_474 <= 40.5):
        p_fit = Q2DelayParams(tau_inst=12.0, V_eff=84.0, Q_base=0.35, T_m=6.0, source="train_fold_prior_bounded")

    if mode == "fixed_lag":
        q_meds = [float(np.median(_estimate_smooth_q_o2(h.t_phys_seg[h.segment_id == 0], h.o2_seg[h.segment_id == 0], h.segment_id[h.segment_id == 0]))) for h in train_heats]
        q_ref = float(np.median(q_meds))
        med_tau = float(p_fit.tau_eff_at_flow(q_ref))
        return Q2DelayParams(tau_inst=med_tau, V_eff=1e-6, Q_base=0.0, T_m=0.0, source="train_fold_fixed_lag")

    return p_fit


def build_aligned_targets(
    heat: Q3HeatData,
    params: Q2DelayParams,
    mode: str = "dynamic_fopdt",
) -> AlignedTargetPack:
    """
    Construct bath-aligned target trajectories y(t + tau_s(t)) with strict right-censoring.

    Inside the right-censored tail (t_seg + tau_s > t_seg_end), targets are set to NaN
    and NEVER clipped to t_seg_end. On reblow segment_id == 1 or mode == 'no_lag', tau_s = 0.0.
    """
    if mode not in VALID_DELAY_MODES:
        raise ValueError(f"Unsupported delay mode '{mode}'; expected one of {VALID_DELAY_MODES}")

    n = heat.n_rows
    q_o2_smooth = _estimate_smooth_q_o2(heat.t_phys_seg, heat.o2_seg, heat.segment_id)
    tau_s = np.zeros(n, dtype=np.float64)
    y_co = np.full(n, np.nan, dtype=np.float64)
    y_co2 = np.full(n, np.nan, dtype=np.float64)
    observable = np.zeros(n, dtype=bool)
    right_censored = np.zeros(n, dtype=bool)

    for seg in np.unique(heat.segment_id):
        idx = np.where(heat.segment_id == seg)[0]
        t_s = heat.t_phys_seg[idx]
        t_end = float(t_s[-1])

        if int(seg) == 1 or mode == "no_lag":
            tau_seg = np.zeros(len(idx), dtype=np.float64)
        elif mode == "fixed_lag":
            tau_raw = params.tau_eff_at_flow(q_o2_smooth[idx])
            tau_seg = np.full(len(idx), float(np.median(tau_raw)), dtype=np.float64)
        else:
            tau_seg = params.tau_eff_at_flow(q_o2_smooth[idx])

        tau_s[idx] = tau_seg
        t_query = t_s + tau_seg
        rc_seg = t_query > t_end + 1e-9
        obs_seg = ~rc_seg

        right_censored[idx] = rc_seg
        observable[idx] = obs_seg

        if np.any(obs_seg):
            obs_idx = idx[obs_seg]
            t_q_obs = t_query[obs_seg]
            y_co[obs_idx] = np.interp(t_q_obs, t_s, heat.co[idx])
            y_co2[obs_idx] = np.interp(t_q_obs, t_s, heat.co2[idx])

    train_valid = observable & (~heat.gas_flatline_mask)
    return AlignedTargetPack(
        tau_s=tau_s,
        q_o2_smooth=q_o2_smooth,
        y_co_aligned=y_co,
        y_co2_aligned=y_co2,
        observable_mask=observable,
        right_censored_mask=right_censored,
        train_valid_mask=train_valid,
    )


def export_delay_contract_json(
    fold_params_map: dict[str, Q2DelayParams],
    heats: Sequence[Q3HeatData],
    out_path: Path,
) -> dict:
    """Export LOHO delay parameters and right-censored windows to UTF-8 JSON."""
    if not fold_params_map:
        raise ValueError("fold_params_map must not be empty")

    vals = list(fold_params_map.values())
    top_tau_inst = float(np.median([p.tau_inst for p in vals]))
    top_v_eff = float(np.median([p.V_eff for p in vals]))
    top_q_base = float(np.median([p.Q_base for p in vals]))
    top_t_m = float(np.median([p.T_m for p in vals]))
    top_params = Q2DelayParams(
        tau_inst=top_tau_inst,
        V_eff=max(top_v_eff, 1e-6),
        Q_base=max(top_q_base, 0.0),
        T_m=max(top_t_m, 0.0),
        source="loho_median_aggregate",
    )

    fold_payload: dict[str, dict[str, float | str]] = {}
    for tag, p in sorted(fold_params_map.items()):
        fold_payload[tag] = {
            "tau_inst": round(float(p.tau_inst), 6),
            "V_eff": round(float(p.V_eff), 6),
            "Q_base": round(float(p.Q_base), 6),
            "T_m": round(float(p.T_m), 6),
            "tau_at_2_4_m3s": round(float(p.tau_eff_at_flow(2.4)), 4),
            "tau_at_4_74_m3s": round(float(p.tau_eff_at_flow(4.74)), 4),
            "source": str(p.source),
        }

    rc_windows: dict[str, dict[str, float | int | None]] = {}
    for h in heats:
        p = fold_params_map.get(h.tag, top_params)
        pack = build_aligned_targets(h, p, mode="dynamic_fopdt")
        m0 = h.segment_id == 0
        rc0 = pack.right_censored_mask & m0
        t0 = h.t_phys_seg[m0]
        censor_start = float(h.t_phys_seg[rc0][0]) if np.any(rc0) else None
        tau_censor = float(pack.tau_s[rc0][0]) if np.any(rc0) else None
        rc_windows[h.tag] = {
            "t_seg0_end_s": round(float(t0[-1]), 4),
            "n_seg0_total": int(np.sum(m0)),
            "n_seg0_observable": int(np.sum(pack.observable_mask & m0)),
            "n_seg0_right_censored": int(np.sum(rc0)),
            "censor_start_t_s": round(censor_start, 4) if censor_start is not None else None,
            "tau_at_censor_start_s": round(tau_censor, 4) if tau_censor is not None else None,
        }

    payload = {
        "schema_version": "q3_delay_contract_v1",
        "tau_inst": round(float(top_params.tau_inst), 6),
        "V_eff": round(float(top_params.V_eff), 6),
        "Q_base": round(float(top_params.Q_base), 6),
        "T_m": round(float(top_params.T_m), 6),
        "tau_at_2_4_m3s": round(float(top_params.tau_eff_at_flow(2.4)), 4),
        "tau_at_4_74_m3s": round(float(top_params.tau_eff_at_flow(4.74)), 4),
        "fold_params": fold_payload,
        "right_censored_windows": rc_windows,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
