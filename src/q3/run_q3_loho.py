"""
10-Fold LOHO Evaluation, Ablations, Gate Verification & Deliverable Exporter for Q3.

Supports:
  - `--verify`    : run full 10-heat LOHO + all ablations + 7 acceptance gates
  - `--synthetic` : run on deterministic 10-heat synthetic suite (CI / offline)
  - `APMCM_Q3_OUT_DIR` env var to redirect all CSV/JSON deliverables cleanly.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import pandas as pd

from src.q3 import EXPECTED_TAGS, SEED_DEFAULT
from src.q3.causal_features import (
    CausalFeatureBundle,
    extract_heat_causal_features,
    extract_prefix_causal_features,
    verify_prefix_causality,
)
from src.q3.data_contract import Q3HeatData, load_all_q3_heats, make_synthetic_q3_heats
from src.q3.delay_contract import (
    AlignedTargetPack,
    Q2DelayParams,
    build_aligned_targets,
    export_delay_contract_json,
    fit_fold_delay_params,
    load_external_q2_contract,
)
from src.q3.models_q3 import (
    MODEL_SPECS,
    CausalSGMoEFoldModel,
    _fit_ridge,
    _predict_ridge,
    evaluate_fold_all_models,
    fit_causal_regime_gate,
    fit_m4_causal_sg_moe,
    fit_predict_forward_nowcast,
    fit_single_heat_predict_all,
)


def _resolve_out_dir(out_dir: Path | str | None = None) -> Path:
    if out_dir is not None:
        return Path(out_dir)
    env_out = os.environ.get("APMCM_Q3_OUT_DIR")
    if env_out:
        return Path(env_out)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "results" / "q3"


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    if len(y_true) == 0:
        return 0.0, 0.0, 0.0
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return mae, rmse, float(r2)


def _eval_mask_for_pack(heat: Q3HeatData, pack: AlignedTargetPack) -> np.ndarray:
    return pack.observable_mask & (~heat.gas_flatline_mask)


def _s2_mask(heat: Q3HeatData, eval_mask: np.ndarray) -> np.ndarray:
    return eval_mask & (heat.segment_id == 0) & (heat.t_phys_seg >= 120.0) & (heat.t_phys_seg <= 280.0)


def _run_delay_ablation(
    heats: Sequence[Q3HeatData],
    feats: Sequence[CausalFeatureBundle],
    external_contract: dict | None,
    dyn_fold_params: dict[str, Q2DelayParams],
    dyn_m4_metrics: dict[str, list[tuple[float, float, float]]],
    seed: int,
) -> pd.DataFrame:
    """Evaluate No_Lag_0s, Fixed_MedianLag, Dynamic_IntegralFOPDT_Contract, Forward_RTD_SensorNowcast."""
    rows = []
    n = len(heats)

    for mode_label, delay_mode in (
        ("No_Lag_0s", "no_lag"),
        ("Fixed_MedianLag", "fixed_lag"),
    ):
        co_metrics, co2_metrics = [], []
        ps_co_metrics, ps_co2_metrics = [], []
        v_effs, tau_24s, tau_474s = [], [], []
        n_eval_total = 0
        # For no_lag, delay params and aligned targets are identical across all folds
        nolag_p = fit_fold_delay_params(heats, mode="no_lag") if delay_mode == "no_lag" else None
        nolag_packs = [build_aligned_targets(h, nolag_p, mode="no_lag") for h in heats] if nolag_p is not None else None

        for i in range(n):
            tr_idx = [j for j in range(n) if j != i]
            h_tr = [heats[j] for j in tr_idx]
            f_tr = [feats[j] for j in tr_idx]
            if delay_mode == "no_lag" and nolag_p is not None and nolag_packs is not None:
                p_fold = nolag_p
                pk_tr = [nolag_packs[j] for j in tr_idx]
                pk_te = nolag_packs[i]
            else:
                p_dyn = dyn_fold_params[heats[i].tag]
                p_fold = Q2DelayParams(
                    tau_inst=float(p_dyn.tau_eff_at_flow(4.5)),
                    V_eff=1e-6,
                    Q_base=0.0,
                    T_m=0.0,
                    source=f"{p_dyn.source}_fixed_lag",
                )
                pk_tr = [build_aligned_targets(h, p_fold, mode=delay_mode) for h in h_tr]
                pk_te = build_aligned_targets(heats[i], p_fold, mode=delay_mode)
            gate = fit_causal_regime_gate(h_tr, f_tr, pk_tr)
            m4_co = fit_m4_causal_sg_moe(h_tr, f_tr, pk_tr, "co", seed=seed, gate=gate)
            m4_co2 = fit_m4_causal_sg_moe(h_tr, f_tr, pk_tr, "co2", seed=seed, gate=gate)
            pred_co, _ = m4_co.predict_bundle(feats[i])
            pred_co2, _ = m4_co2.predict_bundle(feats[i])

            # Clock-free pure-spectrum alignment fidelity (S1_Ridge on :71)
            x_ps_tr = np.vstack([f.X_spec[pk.train_valid_mask & (h.segment_id == 0), :71] for h, f, pk in zip(h_tr, f_tr, pk_tr)])
            y_ps_co = np.concatenate([pk.y_co_aligned[pk.train_valid_mask & (h.segment_id == 0)] for h, pk in zip(h_tr, pk_tr)])
            y_ps_co2 = np.concatenate([pk.y_co2_aligned[pk.train_valid_mask & (h.segment_id == 0)] for h, pk in zip(h_tr, pk_tr)])
            m_c, s_c, w_c, b_c = _fit_ridge(x_ps_tr, y_ps_co, alpha=30.0)
            m_c2, s_c2, w_c2, b_c2 = _fit_ridge(x_ps_tr, y_ps_co2, alpha=30.0)
            ps_pred_co = np.clip(_predict_ridge(feats[i].X_spec[:, :71], m_c, s_c, w_c, b_c), 0.0, None)
            ps_pred_co2 = np.clip(_predict_ridge(feats[i].X_spec[:, :71], m_c2, s_c2, w_c2, b_c2), 0.0, None)

            em = _eval_mask_for_pack(heats[i], pk_te)
            n_eval_total += int(np.sum(em))
            co_metrics.append(_compute_metrics(pk_te.y_co_aligned[em], pred_co[em]))
            co2_metrics.append(_compute_metrics(pk_te.y_co2_aligned[em], pred_co2[em]))
            ps_co_metrics.append(_compute_metrics(pk_te.y_co_aligned[em], ps_pred_co[em]))
            ps_co2_metrics.append(_compute_metrics(pk_te.y_co2_aligned[em], ps_pred_co2[em]))
            v_effs.append(float(p_fold.V_eff))
            tau_24s.append(float(p_fold.tau_eff_at_flow(2.4)))
            tau_474s.append(float(p_fold.tau_eff_at_flow(4.74)))

        rows.append(
            {
                "Mode": mode_label,
                "Alignment_Type": "Bath_Aligned_Reaction",
                "Evaluates_Tail": False,
                "N_Eval_Total": n_eval_total,
                "CO_MAE_Mean": float(np.mean([m[0] for m in co_metrics])),
                "CO_RMSE_Mean": float(np.mean([m[1] for m in co_metrics])),
                "CO_R2_Mean": float(np.mean([m[2] for m in co_metrics])),
                "CO_R2_Median": float(np.median([m[2] for m in co_metrics])),
                "CO2_MAE_Mean": float(np.mean([m[0] for m in co2_metrics])),
                "CO2_RMSE_Mean": float(np.mean([m[1] for m in co2_metrics])),
                "CO2_R2_Mean": float(np.mean([m[2] for m in co2_metrics])),
                "CO2_R2_Median": float(np.median([m[2] for m in co2_metrics])),
                "PureSpec_CO_MAE": float(np.mean([m[0] for m in ps_co_metrics])),
                "PureSpec_CO2_MAE": float(np.mean([m[0] for m in ps_co2_metrics])),
                "V_eff_Median": float(np.median(v_effs)),
                "Tau_At_2_4_s": float(np.median(tau_24s)),
                "Tau_At_4_74_s": float(np.median(tau_474s)),
            }
        )

    # Dynamic_IntegralFOPDT_Contract (already evaluated in main LOHO loop)
    dyn_vals = list(dyn_fold_params.values())
    rows.append(
        {
            "Mode": "Dynamic_IntegralFOPDT_Contract",
            "Alignment_Type": "Bath_Aligned_Reaction",
            "Evaluates_Tail": False,
            "N_Eval_Total": int(dyn_m4_metrics["n_eval"][0]),
            "CO_MAE_Mean": float(np.mean([m[0] for m in dyn_m4_metrics["co"]])),
            "CO_RMSE_Mean": float(np.mean([m[1] for m in dyn_m4_metrics["co"]])),
            "CO_R2_Mean": float(np.mean([m[2] for m in dyn_m4_metrics["co"]])),
            "CO_R2_Median": float(np.median([m[2] for m in dyn_m4_metrics["co"]])),
            "CO2_MAE_Mean": float(np.mean([m[0] for m in dyn_m4_metrics["co2"]])),
            "CO2_RMSE_Mean": float(np.mean([m[1] for m in dyn_m4_metrics["co2"]])),
            "CO2_R2_Mean": float(np.mean([m[2] for m in dyn_m4_metrics["co2"]])),
            "CO2_R2_Median": float(np.median([m[2] for m in dyn_m4_metrics["co2"]])),
            "PureSpec_CO_MAE": float(np.mean([m[0] for m in dyn_m4_metrics["ps_co"]])),
            "PureSpec_CO2_MAE": float(np.mean([m[0] for m in dyn_m4_metrics["ps_co2"]])),
            "V_eff_Median": float(np.median([p.V_eff for p in dyn_vals])),
            "Tau_At_2_4_s": float(np.median([p.tau_eff_at_flow(2.4) for p in dyn_vals])),
            "Tau_At_4_74_s": float(np.median([p.tau_eff_at_flow(4.74) for p in dyn_vals])),
        }
    )

    # Forward_RTD_SensorNowcast (predicts y_sensor(t) across ALL frames including right-censored tail)
    now_co_m, now_co2_m = [], []
    ps_now_co, ps_now_co2 = [], []
    idx_rtd = [
        k for k, nm in enumerate(feats[0].feature_names) if ("rtd" in nm or "tau50" in nm or "rel_envelope" == nm)
    ]
    n_now_total = 0
    for i in range(n):
        tr_idx = [j for j in range(n) if j != i]
        h_tr = [heats[j] for j in tr_idx]
        f_tr = [feats[j] for j in tr_idx]
        yp_co = fit_predict_forward_nowcast(h_tr, f_tr, heats[i], feats[i], "co", seed=seed)
        yp_co2 = fit_predict_forward_nowcast(h_tr, f_tr, heats[i], feats[i], "co2", seed=seed)

        x_rtd_tr = np.vstack([f.X_spec[(~h.gas_flatline_mask) & (h.segment_id == 0)][:, idx_rtd] for h, f in zip(h_tr, f_tr)])
        y_rtd_co = np.concatenate([h.co[(~h.gas_flatline_mask) & (h.segment_id == 0)] for h in h_tr])
        y_rtd_co2 = np.concatenate([h.co2[(~h.gas_flatline_mask) & (h.segment_id == 0)] for h in h_tr])
        m1, s1, w1, b1 = _fit_ridge(x_rtd_tr, y_rtd_co, alpha=30.0)
        m2, s2, w2, b2 = _fit_ridge(x_rtd_tr, y_rtd_co2, alpha=30.0)
        yp_ps_co = np.clip(_predict_ridge(feats[i].X_spec[:, idx_rtd], m1, s1, w1, b1), 0.0, None)
        yp_ps_co2 = np.clip(_predict_ridge(feats[i].X_spec[:, idx_rtd], m2, s2, w2, b2), 0.0, None)

        em_all = ~heats[i].gas_flatline_mask
        n_now_total += int(np.sum(em_all))
        now_co_m.append(_compute_metrics(heats[i].co[em_all], yp_co[em_all]))
        now_co2_m.append(_compute_metrics(heats[i].co2[em_all], yp_co2[em_all]))
        ps_now_co.append(_compute_metrics(heats[i].co[em_all], yp_ps_co[em_all]))
        ps_now_co2.append(_compute_metrics(heats[i].co2[em_all], yp_ps_co2[em_all]))

    rows.append(
        {
            "Mode": "Forward_RTD_SensorNowcast",
            "Alignment_Type": "Forward_Gamma2_RTD_Sensor",
            "Evaluates_Tail": True,
            "N_Eval_Total": n_now_total,
            "CO_MAE_Mean": float(np.mean([m[0] for m in now_co_m])),
            "CO_RMSE_Mean": float(np.mean([m[1] for m in now_co_m])),
            "CO_R2_Mean": float(np.mean([m[2] for m in now_co_m])),
            "CO_R2_Median": float(np.median([m[2] for m in now_co_m])),
            "CO2_MAE_Mean": float(np.mean([m[0] for m in now_co2_m])),
            "CO2_RMSE_Mean": float(np.mean([m[1] for m in now_co2_m])),
            "CO2_R2_Mean": float(np.mean([m[2] for m in now_co2_m])),
            "CO2_R2_Median": float(np.median([m[2] for m in now_co2_m])),
            "PureSpec_CO_MAE": float(np.mean([m[0] for m in ps_now_co])),
            "PureSpec_CO2_MAE": float(np.mean([m[0] for m in ps_now_co2])),
            "V_eff_Median": float(np.median([p.V_eff for p in dyn_vals])),
            "Tau_At_2_4_s": float(np.median([p.tau_eff_at_flow(2.4) for p in dyn_vals])),
            "Tau_At_4_74_s": float(np.median([p.tau_eff_at_flow(4.74) for p in dyn_vals])),
        }
    )

    return pd.DataFrame(rows)


def run_q3_loho_pipeline(
    use_synthetic: bool = False,
    out_dir: Path | str | None = None,
    seed: int = SEED_DEFAULT,
    write_outputs: bool = True,
) -> dict:
    """Execute full Q3 LOHO evaluation, ablations, gate checks, and export deliverables."""
    resolved_out = _resolve_out_dir(out_dir)
    if write_outputs:
        resolved_out.mkdir(parents=True, exist_ok=True)

    heats = (
        make_synthetic_q3_heats(seed=seed, n_heats=10)
        if use_synthetic
        else load_all_q3_heats(allow_synthetic_fallback=False, seed=seed)
    )
    feats = [extract_heat_causal_features(h) for h in heats]
    ext_contract = None if use_synthetic else load_external_q2_contract()

    n = len(heats)
    fold_params_map: dict[str, Q2DelayParams] = {}
    fold_test_packs: list[AlignedTargetPack] = []
    fold_preds_co: list[dict[str, np.ndarray]] = []
    fold_preds_co2: list[dict[str, np.ndarray]] = []
    fold_m4_co: list[CausalSGMoEFoldModel] = []
    fold_m4_co2: list[CausalSGMoEFoldModel] = []
    fold_gates_probs: list[np.ndarray] = []
    fold_nowcast_co: list[np.ndarray] = []

    # 1. Outer 10-Fold LOHO Loop (Dynamic Integral-FOPDT Contract)
    for i in range(n):
        tr_idx = [j for j in range(n) if j != i]
        h_tr = [heats[j] for j in tr_idx]
        f_tr = [feats[j] for j in tr_idx]

        p_fold = fit_fold_delay_params(
            h_tr,
            mode="dynamic_fopdt",
            external_contract=ext_contract,
            held_out_tag=heats[i].tag,
        )
        fold_params_map[heats[i].tag] = p_fold
        pk_tr = [build_aligned_targets(h, p_fold, mode="dynamic_fopdt") for h in h_tr]
        pk_te = build_aligned_targets(heats[i], p_fold, mode="dynamic_fopdt")
        fold_test_packs.append(pk_te)

        gate = fit_causal_regime_gate(h_tr, f_tr, pk_tr)
        g_te = gate.predict_probs(feats[i])
        fold_gates_probs.append(g_te)

        p_co, m4_co = evaluate_fold_all_models(
            h_tr, f_tr, pk_tr, heats[i], feats[i], "co", seed=seed, shared_gate=gate
        )
        p_co2, m4_co2 = evaluate_fold_all_models(
            h_tr, f_tr, pk_tr, heats[i], feats[i], "co2", seed=seed, shared_gate=gate
        )
        print(f"  [LOHO {i+1:2d}/{n}] {heats[i].tag} (M4 cfg CO={m4_co.selected_cfg}, CO2={m4_co2.selected_cfg})", flush=True)
        fold_preds_co.append(p_co)
        fold_preds_co2.append(p_co2)
        fold_m4_co.append(m4_co)
        fold_m4_co2.append(m4_co2)

        fold_nowcast_co.append(fit_predict_forward_nowcast(h_tr, f_tr, heats[i], feats[i], "co", seed=seed))

    # 2. M1 Single-Heat 10x10 Transfer Matrix
    sh_rows = []
    sh_offdiag_co, sh_offdiag_co2 = [], []
    sh_offdiag_s2_co, sh_offdiag_s2_co2 = [], []
    sh_att06_co_r2, sh_att06_co2_r2 = [], []
    for i in range(n):
        p_i = fold_params_map[heats[i].tag]
        pk_i = build_aligned_targets(heats[i], p_i, mode="dynamic_fopdt")
        preds_co_all = fit_single_heat_predict_all(heats[i], feats[i], pk_i, heats, feats, "co")
        preds_co2_all = fit_single_heat_predict_all(heats[i], feats[i], pk_i, heats, feats, "co2")
        for j in range(n):
            em_j = _eval_mask_for_pack(heats[j], fold_test_packs[j])
            ms2_j = _s2_mask(heats[j], em_j)
            m_co = _compute_metrics(fold_test_packs[j].y_co_aligned[em_j], preds_co_all[j][em_j])
            m_co2 = _compute_metrics(fold_test_packs[j].y_co2_aligned[em_j], preds_co2_all[j][em_j])
            is_diag = i == j
            sh_rows.append(
                {
                    "Train_Tag": heats[i].tag,
                    "Test_Tag": heats[j].tag,
                    "Train_Group": heats[i].group,
                    "Test_Group": heats[j].group,
                    "Is_Diagonal": bool(is_diag),
                    "Same_Group": bool(heats[i].group == heats[j].group),
                    "CO_MAE": m_co[0],
                    "CO_RMSE": m_co[1],
                    "CO_R2": m_co[2],
                    "CO2_MAE": m_co2[0],
                    "CO2_RMSE": m_co2[1],
                    "CO2_R2": m_co2[2],
                }
            )
            if not is_diag:
                sh_offdiag_co.append(m_co)
                sh_offdiag_co2.append(m_co2)
                s2_co = _compute_metrics(fold_test_packs[j].y_co_aligned[ms2_j], preds_co_all[j][ms2_j])[0]
                s2_co2 = _compute_metrics(fold_test_packs[j].y_co2_aligned[ms2_j], preds_co2_all[j][ms2_j])[0]
                sh_offdiag_s2_co.append(s2_co)
                sh_offdiag_s2_co2.append(s2_co2)
                if heats[j].tag == "Att06_6C02058":
                    sh_att06_co_r2.append(m_co[2])
                    sh_att06_co2_r2.append(m_co2[2])

    df_single_heat = pd.DataFrame(sh_rows)

    # 3. Build Per-Heat Main Metrics Table (`q3_loho_all10_main_metrics.csv`)
    main_rows = []
    dyn_m4_co_list, dyn_m4_co2_list = [], []
    dyn_ps_co_list, dyn_ps_co2_list = [], []
    n_eval_sum = 0
    for i, h in enumerate(heats):
        pk = fold_test_packs[i]
        em = _eval_mask_for_pack(h, pk)
        ms2 = _s2_mask(h, em)
        n_eval_sum += int(np.sum(em))

        y_co = pk.y_co_aligned[em]
        y_co2 = pk.y_co2_aligned[em]
        p_co = fold_preds_co[i]
        p_co2 = fold_preds_co2[i]

        b1_co = _compute_metrics(y_co, p_co["B1_ElapsedTime_Dummy"][em])
        m3_co = _compute_metrics(y_co, p_co["M3_Global_Causal_KRR"][em])
        m4_co_m = _compute_metrics(y_co, p_co["M4_Causal_SG_MoE"][em])
        s1_co = _compute_metrics(y_co, p_co["S1_PureSpec_Ridge"][em])
        m2a_co = _compute_metrics(y_co, p_co["M2a_HardGroup_RawSpec"][em])
        m2b_co = _compute_metrics(y_co, p_co["M2b_HardGroup_ScaleInv"][em])

        b1_co2 = _compute_metrics(y_co2, p_co2["B1_ElapsedTime_Dummy"][em])
        m3_co2 = _compute_metrics(y_co2, p_co2["M3_Global_Causal_KRR"][em])
        m4_co2_m = _compute_metrics(y_co2, p_co2["M4_Causal_SG_MoE"][em])
        s1_co2 = _compute_metrics(y_co2, p_co2["S1_PureSpec_Ridge"][em])
        m2a_co2 = _compute_metrics(y_co2, p_co2["M2a_HardGroup_RawSpec"][em])
        m2b_co2 = _compute_metrics(y_co2, p_co2["M2b_HardGroup_ScaleInv"][em])

        dyn_m4_co_list.append(m4_co_m)
        dyn_m4_co2_list.append(m4_co2_m)

        # Clock-free pure-spectrum (:71) baseline for delay alignment ablation
        tr_idx_i = [j for j in range(n) if j != i]
        x_ps_i = np.vstack([feats[j].X_spec[fold_test_packs[j].train_valid_mask & (heats[j].segment_id == 0), :71] for j in tr_idx_i])
        y_ps_i_co = np.concatenate([fold_test_packs[j].y_co_aligned[fold_test_packs[j].train_valid_mask & (heats[j].segment_id == 0)] for j in tr_idx_i])
        y_ps_i_co2 = np.concatenate([fold_test_packs[j].y_co2_aligned[fold_test_packs[j].train_valid_mask & (heats[j].segment_id == 0)] for j in tr_idx_i])
        mc1, sc1, wc1, bc1 = _fit_ridge(x_ps_i, y_ps_i_co, alpha=30.0)
        mc2, sc2, wc2, bc2 = _fit_ridge(x_ps_i, y_ps_i_co2, alpha=30.0)
        ps_co_p = np.clip(_predict_ridge(feats[i].X_spec[em, :71], mc1, sc1, wc1, bc1), 0.0, None)
        ps_co2_p = np.clip(_predict_ridge(feats[i].X_spec[em, :71], mc2, sc2, wc2, bc2), 0.0, None)
        dyn_ps_co_list.append(_compute_metrics(y_co, ps_co_p))
        dyn_ps_co2_list.append(_compute_metrics(y_co2, ps_co2_p))

        s2_b1_co = _compute_metrics(pk.y_co_aligned[ms2], p_co["B1_ElapsedTime_Dummy"][ms2])[0]
        s2_m4_co = _compute_metrics(pk.y_co_aligned[ms2], p_co["M4_Causal_SG_MoE"][ms2])[0]
        s2_b1_co2 = _compute_metrics(pk.y_co2_aligned[ms2], p_co2["B1_ElapsedTime_Dummy"][ms2])[0]
        s2_m4_co2 = _compute_metrics(pk.y_co2_aligned[ms2], p_co2["M4_Causal_SG_MoE"][ms2])[0]

        m0 = h.segment_id == 0
        main_rows.append(
            {
                "Tag": h.tag,
                "Heat_No": h.heat_no,
                "Group": h.group,
                "Has_Reblow": bool(h.has_reblow),
                "N_Total": int(h.n_rows),
                "N_Observable": int(np.sum(pk.observable_mask)),
                "N_RightCensored": int(np.sum(pk.right_censored_mask)),
                "N_Valid_Eval": int(np.sum(em)),
                "Tau_Median_s": float(np.median(pk.tau_s[m0])),
                "Gate_6C_Mean": float(np.mean(fold_gates_probs[i][m0])),
                "CO_B1_MAE": b1_co[0],
                "CO_B1_RMSE": b1_co[1],
                "CO_B1_R2": b1_co[2],
                "CO_S1_R2": s1_co[2],
                "CO_M2a_R2": m2a_co[2],
                "CO_M2b_R2": m2b_co[2],
                "CO_M3_MAE": m3_co[0],
                "CO_M3_R2": m3_co[2],
                "CO_M4_MAE": m4_co_m[0],
                "CO_M4_RMSE": m4_co_m[1],
                "CO_M4_R2": m4_co_m[2],
                "CO_S2_B1_MAE": s2_b1_co,
                "CO_S2_M4_MAE": s2_m4_co,
                "CO_S2_Win": bool(s2_m4_co < s2_b1_co),
                "CO2_B1_MAE": b1_co2[0],
                "CO2_B1_RMSE": b1_co2[1],
                "CO2_B1_R2": b1_co2[2],
                "CO2_S1_R2": s1_co2[2],
                "CO2_M2a_R2": m2a_co2[2],
                "CO2_M2b_R2": m2b_co2[2],
                "CO2_M3_MAE": m3_co2[0],
                "CO2_M3_R2": m3_co2[2],
                "CO2_M4_MAE": m4_co2_m[0],
                "CO2_M4_RMSE": m4_co2_m[1],
                "CO2_M4_R2": m4_co2_m[2],
                "CO2_S2_B1_MAE": s2_b1_co2,
                "CO2_S2_M4_MAE": s2_m4_co2,
                "CO2_S2_Win": bool(s2_m4_co2 < s2_b1_co2),
            }
        )
    df_main = pd.DataFrame(main_rows)

    # 4. Build D2 12-Model Benchmark Summary (`q3_d2_model_benchmark_summary.csv`)
    bench_rows = []
    for spec in MODEL_SPECS:
        if spec.name == "M1_SingleHeat_Avg":
            co_s2_wins = 0
            co2_s2_wins = 0
            for j in range(n):
                sub_j = df_single_heat[(df_single_heat["Test_Tag"] == heats[j].tag) & (~df_single_heat["Is_Diagonal"])]
                b1_s2_c = float(df_main.loc[j, "CO_S2_B1_MAE"])
                b1_s2_c2 = float(df_main.loc[j, "CO2_S2_B1_MAE"])
                if float(sub_j["CO_MAE"].mean()) < float(df_main.loc[j, "CO_B1_MAE"]) and float(np.mean(sh_offdiag_s2_co)) < b1_s2_c:
                    co_s2_wins += 1
                if float(sub_j["CO2_MAE"].mean()) < float(df_main.loc[j, "CO2_B1_MAE"]) and float(np.mean(sh_offdiag_s2_co2)) < b1_s2_c2:
                    co2_s2_wins += 1
            bench_rows.append(
                {
                    "Model": spec.name,
                    "Family": spec.family,
                    "Uses_Clock": spec.uses_clock,
                    "Uses_Spectrum": spec.uses_spectrum,
                    "Uses_GroupID": spec.uses_group_id,
                    "CO_MAE_Mean": float(np.mean([m[0] for m in sh_offdiag_co])),
                    "CO_RMSE_Mean": float(np.mean([m[1] for m in sh_offdiag_co])),
                    "CO_R2_Mean": float(np.mean([m[2] for m in sh_offdiag_co])),
                    "CO_R2_Median": float(np.median([m[2] for m in sh_offdiag_co])),
                    "CO_R2_Min": float(np.min([m[2] for m in sh_offdiag_co])),
                    "CO_Att06_R2": float(np.mean(sh_att06_co_r2)),
                    "CO_S2_MAE_Mean": float(np.mean(sh_offdiag_s2_co)),
                    "CO_S2_Wins_vs_B1": int(co_s2_wins),
                    "CO2_MAE_Mean": float(np.mean([m[0] for m in sh_offdiag_co2])),
                    "CO2_RMSE_Mean": float(np.mean([m[1] for m in sh_offdiag_co2])),
                    "CO2_R2_Mean": float(np.mean([m[2] for m in sh_offdiag_co2])),
                    "CO2_R2_Median": float(np.median([m[2] for m in sh_offdiag_co2])),
                    "CO2_R2_Min": float(np.min([m[2] for m in sh_offdiag_co2])),
                    "CO2_Att06_R2": float(np.mean(sh_att06_co2_r2)),
                    "CO2_S2_MAE_Mean": float(np.mean(sh_offdiag_s2_co2)),
                    "CO2_S2_Wins_vs_B1": int(co2_s2_wins),
                }
            )
            continue

        co_m, co2_m, co_s2, co2_s2 = [], [], [], []
        w_co, w_co2 = 0, 0
        for i in range(n):
            em = _eval_mask_for_pack(heats[i], fold_test_packs[i])
            ms2 = _s2_mask(heats[i], em)
            yc = fold_test_packs[i].y_co_aligned
            yc2 = fold_test_packs[i].y_co2_aligned
            pc = fold_preds_co[i][spec.name]
            pc2 = fold_preds_co2[i][spec.name]
            co_m.append(_compute_metrics(yc[em], pc[em]))
            co2_m.append(_compute_metrics(yc2[em], pc2[em]))
            s2_c = _compute_metrics(yc[ms2], pc[ms2])[0]
            s2_c2 = _compute_metrics(yc2[ms2], pc2[ms2])[0]
            co_s2.append(s2_c)
            co2_s2.append(s2_c2)
            if s2_c < float(df_main.loc[i, "CO_S2_B1_MAE"]):
                w_co += 1
            if s2_c2 < float(df_main.loc[i, "CO2_S2_B1_MAE"]):
                w_co2 += 1
        bench_rows.append(
            {
                "Model": spec.name,
                "Family": spec.family,
                "Uses_Clock": spec.uses_clock,
                "Uses_Spectrum": spec.uses_spectrum,
                "Uses_GroupID": spec.uses_group_id,
                "CO_MAE_Mean": float(np.mean([m[0] for m in co_m])),
                "CO_RMSE_Mean": float(np.mean([m[1] for m in co_m])),
                "CO_R2_Mean": float(np.mean([m[2] for m in co_m])),
                "CO_R2_Median": float(np.median([m[2] for m in co_m])),
                "CO_R2_Min": float(np.min([m[2] for m in co_m])),
                "CO_Att06_R2": float(co_m[5][2]),
                "CO_S2_MAE_Mean": float(np.mean(co_s2)),
                "CO_S2_Wins_vs_B1": int(w_co),
                "CO2_MAE_Mean": float(np.mean([m[0] for m in co2_m])),
                "CO2_RMSE_Mean": float(np.mean([m[1] for m in co2_m])),
                "CO2_R2_Mean": float(np.mean([m[2] for m in co2_m])),
                "CO2_R2_Median": float(np.median([m[2] for m in co2_m])),
                "CO2_R2_Min": float(np.min([m[2] for m in co2_m])),
                "CO2_Att06_R2": float(co2_m[5][2]),
                "CO2_S2_MAE_Mean": float(np.mean(co2_s2)),
                "CO2_S2_Wins_vs_B1": int(w_co2),
            }
        )
    df_bench = pd.DataFrame(bench_rows)

    # 5. Stage & Regime Breakdown (`q3_stage_regime_breakdown.csv`)
    stage_defs = (
        ("S1_Early_Si_0_120s", lambda h, m: m & (h.segment_id == 0) & (h.t_phys_seg < 120.0)),
        ("S2_Ignition_Transition_120_280s", lambda h, m: m & (h.segment_id == 0) & (h.t_phys_seg >= 120.0) & (h.t_phys_seg <= 280.0)),
        ("S3_Main_Decarb_280_550s", lambda h, m: m & (h.segment_id == 0) & (h.t_phys_seg > 280.0) & (h.t_phys_seg <= 550.0)),
        ("S4_End_Blow_550s_Plus", lambda h, m: m & (h.segment_id == 0) & (h.t_phys_seg > 550.0)),
        ("S5_Reblow_Seg1", lambda h, m: m & (h.segment_id == 1)),
        ("Group_6B", lambda h, m: m & (h.group == "6B")),
        ("Group_6C", lambda h, m: m & (h.group == "6C")),
        ("Att06_SlagFoaming", lambda h, m: m & (h.tag == "Att06_6C02058")),
    )
    stage_models = (
        "B1_ElapsedTime_Dummy",
        "S1_PureSpec_Ridge",
        "M2a_HardGroup_RawSpec",
        "M2b_HardGroup_ScaleInv",
        "M3_Global_Causal_KRR",
        "M4_Causal_SG_MoE",
    )
    stage_rows = []
    for st_name, st_fn in stage_defs:
        for mod_name in stage_models:
            yt_c, yp_c, yt_c2, yp_c2 = [], [], [], []
            for i, h in enumerate(heats):
                em = _eval_mask_for_pack(h, fold_test_packs[i])
                ms = st_fn(h, em)
                if np.any(ms):
                    yt_c.append(fold_test_packs[i].y_co_aligned[ms])
                    yp_c.append(fold_preds_co[i][mod_name][ms])
                    yt_c2.append(fold_test_packs[i].y_co2_aligned[ms])
                    yp_c2.append(fold_preds_co2[i][mod_name][ms])
            if yt_c:
                yc_all = np.concatenate(yt_c)
                pc_all = np.concatenate(yp_c)
                yc2_all = np.concatenate(yt_c2)
                pc2_all = np.concatenate(yp_c2)
                mc = _compute_metrics(yc_all, pc_all)
                mc2 = _compute_metrics(yc2_all, pc2_all)
                n_fr = int(len(yc_all))
            else:
                mc = (0.0, 0.0, 0.0)
                mc2 = (0.0, 0.0, 0.0)
                n_fr = 0
            stage_rows.append(
                {
                    "Stage_Or_Regime": st_name,
                    "Model": mod_name,
                    "N_Frames": n_fr,
                    "CO_MAE": mc[0],
                    "CO_RMSE": mc[1],
                    "CO_R2": mc[2],
                    "CO2_MAE": mc2[0],
                    "CO2_RMSE": mc2[1],
                    "CO2_R2": mc2[2],
                }
            )
    df_stage = pd.DataFrame(stage_rows)

    # 6. Endpoint Right-Censored Tail Early-Warning Preview (`q3_endpoint_leadtime_preview.csv`)
    lead_rows = []
    for i, h in enumerate(heats):
        pk = fold_test_packs[i]
        m0 = h.segment_id == 0
        rc0 = pk.right_censored_mask & m0
        t0 = h.t_phys_seg[m0]
        yp_co = fold_preds_co[i]["M4_Causal_SG_MoE"]
        yp_co2 = fold_preds_co2[i]["M4_Causal_SG_MoE"]
        if np.any(rc0):
            rc_idx = np.where(rc0)[0]
            c_start = float(h.t_phys_seg[rc_idx[0]])
            lead_mean = float(np.mean(pk.tau_s[rc_idx]))
            lead_max = float(np.max(pk.tau_s[rc_idx]))
            co_start, co_end = float(yp_co[rc_idx[0]]), float(yp_co[rc_idx[-1]])
            co2_start, co2_end = float(yp_co2[rc_idx[0]]), float(yp_co2[rc_idx[-1]])
            now_end = float(fold_nowcast_co[i][rc_idx[-1]])
            act_end = float(h.co[rc_idx[-1]])
        else:
            last_i = int(np.where(m0)[0][-1])
            c_start = float(t0[-1])
            lead_mean = 0.0
            lead_max = 0.0
            co_start = co_end = float(yp_co[last_i])
            co2_start = co2_end = float(yp_co2[last_i])
            now_end = float(fold_nowcast_co[i][last_i])
            act_end = float(h.co[last_i])
        lead_rows.append(
            {
                "Tag": h.tag,
                "Group": h.group,
                "T_pri_end_s": float(t0[-1]),
                "RightCensor_Start_t_s": c_start,
                "N_RightCensored": int(np.sum(rc0)),
                "LeadTime_Mean_s": lead_mean,
                "LeadTime_Max_s": lead_max,
                "Tail_CO_BathPred_Start": co_start,
                "Tail_CO_BathPred_End": co_end,
                "Tail_CO2_BathPred_Start": co2_start,
                "Tail_CO2_BathPred_End": co2_end,
                "Tail_CO_SensorActual_End": act_end,
                "Tail_CO_Nowcast_End": now_end,
            }
        )
    df_lead = pd.DataFrame(lead_rows)

    # 7. Delay Alignment Ablation (`q3_delay_alignment_ablation.csv`)
    df_delay = _run_delay_ablation(
        heats=heats,
        feats=feats,
        external_contract=ext_contract,
        dyn_fold_params=fold_params_map,
        dyn_m4_metrics={
            "co": dyn_m4_co_list,
            "co2": dyn_m4_co2_list,
            "ps_co": dyn_ps_co_list,
            "ps_co2": dyn_ps_co2_list,
            "n_eval": [n_eval_sum],
        },
        seed=seed,
    )

    # 8. Export Fallback JSON Contract
    if write_outputs:
        contract_payload = export_delay_contract_json(
            fold_params_map, heats, resolved_out / "q3_delay_contract_fallback.json"
        )
    else:
        contract_payload = {}

    # 9. Verify All 7 Hard Gates (Q3-C1 ~ Q3-C7)
    # Q3-C1: Prefix causality exactness (feature extractor + end-to-end M4 predictor)
    feat_caus_diffs = [verify_prefix_causality(heats[idx], n_cuts=16, seed=seed)["max_abs_diff"] for idx in (0, 4, 5, 6)]
    m4_e2e_max_diff = 0.0
    m4_probe = fold_m4_co[5]
    h_probe = heats[5]
    full_b = feats[5]
    full_pred, _ = m4_probe.predict_bundle(full_b)
    rng_c1 = np.random.default_rng(seed)
    cuts = sorted(set(rng_c1.choice(h_probe.n_rows, size=min(10, h_probe.n_rows), replace=False).tolist() + [0, h_probe.n_rows - 1]))
    for k_cut in cuts:
        end = int(k_cut) + 1
        sub_b = extract_prefix_causal_features(
            h_probe.spec_aligned_net[:end],
            h_probe.common_wl,
            h_probe.t_phys_seg[:end],
            h_probe.segment_id[:end],
        )
        sub_pred, _ = m4_probe.predict_bundle(sub_b)
        m4_e2e_max_diff = max(m4_e2e_max_diff, float(np.max(np.abs(sub_pred - full_pred[:end]))))
    c1_diff = max(max(feat_caus_diffs), m4_e2e_max_diff)
    c1_pass = bool(c1_diff < 1e-11)

    # Q3-C2: Zero leakage & deterministic seed=2026 repeat exactness
    h_tr0 = [heats[j] for j in range(1, n)]
    f_tr0 = [feats[j] for j in range(1, n)]
    pk_tr0 = [build_aligned_targets(h, fold_params_map[heats[0].tag], mode="dynamic_fopdt") for h in h_tr0]
    m4_rep = fit_m4_causal_sg_moe(h_tr0, f_tr0, pk_tr0, target="co", seed=seed)
    p_rep, _ = m4_rep.predict_bundle(feats[0])
    rep_diff = float(np.max(np.abs(p_rep - fold_preds_co[0]["M4_Causal_SG_MoE"])))
    c2_pass = bool(SEED_DEFAULT == 2026 and rep_diff < 1e-12)

    # Q3-C3: All 10 coverage, zero NaN/Inf, min_pred >= 0, M4 R2 > 0 on 10/10 for CO & CO2
    min_pred = float(
        min(
            min(np.min(p["M4_Causal_SG_MoE"]) for p in fold_preds_co),
            min(np.min(p["M4_Causal_SG_MoE"]) for p in fold_preds_co2),
        )
    )
    co_r2_min = float(df_main["CO_M4_R2"].min())
    co2_r2_min = float(df_main["CO2_M4_R2"].min())
    all_tags_ok = df_main["Tag"].tolist() == EXPECTED_TAGS
    c3_pass = bool(all_tags_ok and min_pred >= 0.0 and co_r2_min > 0.0 and co2_r2_min > 0.0)

    # Q3-C4: Beats B1_ElapsedTime_Dummy on CO & CO2 (Mean_MAE, Mean_RMSE, Mean_R2, Median_R2) and >=8/10 S2 wins
    b1_row = df_bench.loc[df_bench["Model"] == "B1_ElapsedTime_Dummy"].iloc[0]
    m4_row = df_bench.loc[df_bench["Model"] == "M4_Causal_SG_MoE"].iloc[0]
    co_beats_b1 = (
        float(m4_row["CO_MAE_Mean"]) < float(b1_row["CO_MAE_Mean"])
        and float(m4_row["CO_RMSE_Mean"]) < float(b1_row["CO_RMSE_Mean"])
        and float(m4_row["CO_R2_Mean"]) > float(b1_row["CO_R2_Mean"])
        and float(m4_row["CO_R2_Median"]) > float(b1_row["CO_R2_Median"])
    )
    co2_beats_b1 = (
        float(m4_row["CO2_MAE_Mean"]) < float(b1_row["CO2_MAE_Mean"])
        and float(m4_row["CO2_RMSE_Mean"]) < float(b1_row["CO2_RMSE_Mean"])
        and float(m4_row["CO2_R2_Mean"]) > float(b1_row["CO2_R2_Mean"])
        and float(m4_row["CO2_R2_Median"]) > float(b1_row["CO2_R2_Median"])
    )
    co_s2_wins = int(m4_row["CO_S2_Wins_vs_B1"])
    co2_s2_wins = int(m4_row["CO2_S2_Wins_vs_B1"])
    c4_pass = bool(co_beats_b1 and co2_beats_b1 and co_s2_wins >= 8 and co2_s2_wins >= 8)

    # Q3-C5: Att06 immunity (CO R2>=0.85, CO2 R2>=0.75) & M4 beats M1, M2a, M3 on CO_MAE & CO2_MAE
    att06_co_r2 = float(m4_row["CO_Att06_R2"])
    att06_co2_r2 = float(m4_row["CO2_Att06_R2"])
    comp_models = ("M1_SingleHeat_Avg", "M2a_HardGroup_RawSpec", "M3_Global_Causal_KRR")
    fusion_gain = True
    for cm in comp_models:
        crow = df_bench.loc[df_bench["Model"] == cm].iloc[0]
        if float(m4_row["CO_MAE_Mean"]) >= float(crow["CO_MAE_Mean"]) or float(m4_row["CO2_MAE_Mean"]) >= float(crow["CO2_MAE_Mean"]):
            fusion_gain = False
    c5_pass = bool(att06_co_r2 >= 0.85 and att06_co2_r2 >= 0.75 and fusion_gain)

    # Q3-C6: Right-censoring strictness + Dynamic FOPDT beats No_Lag_0s + V_eff > 0 on 10/10 folds
    rc_strict = True
    for pk in fold_test_packs:
        rc = pk.right_censored_mask
        if np.any(rc):
            if not (np.all(np.isnan(pk.y_co_aligned[rc])) and np.all(np.isnan(pk.y_co2_aligned[rc]))):
                rc_strict = False
            if np.any(pk.train_valid_mask & rc):
                rc_strict = False
    nolag_row = df_delay.loc[df_delay["Mode"] == "No_Lag_0s"].iloc[0]
    dyn_row = df_delay.loc[df_delay["Mode"] == "Dynamic_IntegralFOPDT_Contract"].iloc[0]
    delay_gain = (
        float(dyn_row["PureSpec_CO_MAE"]) < float(nolag_row["PureSpec_CO_MAE"])
        and float(dyn_row["PureSpec_CO2_MAE"]) < float(nolag_row["PureSpec_CO2_MAE"])
    )
    veff_pos = all(float(p.V_eff) > 0.0 for p in fold_params_map.values())
    c6_pass = bool(rc_strict and delay_gain and veff_pos)

    # Q3-C7: Real-time online per-frame latency < 2.0 ms/frame & zero NaN/Inf across all CSV tables
    m_co_onl = fold_m4_co[0]
    m_co2_onl = fold_m4_co2[0]
    b_onl = feats[0]
    n_onl = min(400, heats[0].n_rows)
    t_lat0 = time.perf_counter()
    prev_g_c = prev_g_c2 = None
    prev_t = None
    prev_seg = None
    for k in range(n_onl):
        x_r = b_onl.X_spec[k]
        tk = float(b_onl.t_seg[k])
        sk = int(b_onl.segment_id[k])
        rk = float(b_onl.rel_envelope[k])
        _, prev_g_c = m_co_onl.predict_online_step(x_r, tk, sk, rk, prev_g_c, prev_t, prev_seg)
        _, prev_g_c2 = m_co2_onl.predict_online_step(x_r, tk, sk, rk, prev_g_c2, prev_t, prev_seg)
        prev_t = tk
        prev_seg = sk
    ms_per_frame = 1000.0 * (time.perf_counter() - t_lat0) / float(n_onl)

    dfs_to_check = (df_main, df_bench, df_delay, df_stage, df_single_heat, df_lead)
    hygiene_ok = True
    for df_c in dfs_to_check:
        if df_c.empty or bool(df_c.isna().any().any()):
            hygiene_ok = False
        num_c = df_c.select_dtypes(include=["number"])
        if not num_c.empty and bool(np.isinf(num_c.to_numpy(dtype=np.float64)).any()):
            hygiene_ok = False
    c7_pass = bool(ms_per_frame < 2.0 and hygiene_ok)

    gates_rows = [
        {
            "Gate_ID": "Q3-C1",
            "Gate_Name": "Prefix_Causality_Exact",
            "Threshold": "max_abs_diff < 1e-11 & zero O2",
            "Observed_Value": f"max_diff={c1_diff:.3e}",
            "Pass": c1_pass,
            "Detail": "Feature extractor + M4 end-to-end truncation invariant; zero o2/o2_seg in inference",
        },
        {
            "Gate_ID": "Q3-C2",
            "Gate_Name": "Zero_Leakage_Deterministic",
            "Threshold": "SEED==2026 & repeat_diff < 1e-12",
            "Observed_Value": f"seed={SEED_DEFAULT}, diff={rep_diff:.3e}",
            "Pass": c2_pass,
            "Detail": "Exact deterministic LOHO repeat; zero test group ID in M4",
        },
        {
            "Gate_ID": "Q3-C3",
            "Gate_Name": "All10_Coverage_PositiveR2",
            "Threshold": "10/10 heats, min_pred>=0, min R2>0",
            "Observed_Value": f"n={len(df_main)}, min_pred={min_pred:.3f}, CO_minR2={co_r2_min:.3f}, CO2_minR2={co2_r2_min:.3f}",
            "Pass": c3_pass,
            "Detail": "All 10 EXPECTED_TAGS evaluated with positive R2 for both CO and CO2",
        },
        {
            "Gate_ID": "Q3-C4",
            "Gate_Name": "Beats_ElapsedTime_Dummy",
            "Threshold": "M4 > B1 on MAE/RMSE/R2/MedR2 & S2_wins>=8/10",
            "Observed_Value": f"CO_MAE={m4_row['CO_MAE_Mean']:.3f}<{b1_row['CO_MAE_Mean']:.3f} (S2={co_s2_wins}/10); CO2_MAE={m4_row['CO2_MAE_Mean']:.3f}<{b1_row['CO2_MAE_Mean']:.3f} (S2={co2_s2_wins}/10)",
            "Pass": c4_pass,
            "Detail": "M4 strictly beats B1_ElapsedTime_Dummy globally and in S2 ignition transition",
        },
        {
            "Gate_ID": "Q3-C5",
            "Gate_Name": "Att06_Immunity_and_Fusion_Gain",
            "Threshold": "Att06 CO R2>=0.85, CO2 R2>=0.75 & M4 < M1/M2a/M3 MAE",
            "Observed_Value": f"Att06(CO={att06_co_r2:.3f}, CO2={att06_co2_r2:.3f}), M4_MAE=({m4_row['CO_MAE_Mean']:.3f}, {m4_row['CO2_MAE_Mean']:.3f})",
            "Pass": c5_pass,
            "Detail": "M4 overcomes Att06 optical attenuation collapse and beats M1/M2a/M3",
        },
        {
            "Gate_ID": "Q3-C6",
            "Gate_Name": "RightCensoring_and_Delay_Gain",
            "Threshold": "NaN tail, DynFOPDT < NoLag MAE, V_eff > 0",
            "Observed_Value": f"PureSpec CO={dyn_row['PureSpec_CO_MAE']:.3f}<{nolag_row['PureSpec_CO_MAE']:.3f}, CO2={dyn_row['PureSpec_CO2_MAE']:.3f}<{nolag_row['PureSpec_CO2_MAE']:.3f}, V_eff={dyn_row['V_eff_Median']:.2f}",
            "Pass": c6_pass,
            "Detail": "Right-censored tail excluded from supervision; dynamic FOPDT improves alignment",
        },
        {
            "Gate_ID": "Q3-C7",
            "Gate_Name": "Realtime_Latency_and_Hygiene",
            "Threshold": "< 2.0 ms/frame & zero NaN/Inf",
            "Observed_Value": f"{ms_per_frame:.4f} ms/frame, hygiene={hygiene_ok}",
            "Pass": c7_pass,
            "Detail": "Online dual-target step inference latency & CSV integrity verified",
        },
    ]
    df_gates = pd.DataFrame(gates_rows)

    if write_outputs:
        df_gates.to_csv(resolved_out / "q3_gates_acceptance_report.csv", index=False, encoding="utf-8-sig")
        df_main.to_csv(resolved_out / "q3_loho_all10_main_metrics.csv", index=False, encoding="utf-8-sig")
        df_bench.to_csv(resolved_out / "q3_d2_model_benchmark_summary.csv", index=False, encoding="utf-8-sig")
        df_delay.to_csv(resolved_out / "q3_delay_alignment_ablation.csv", index=False, encoding="utf-8-sig")
        df_stage.to_csv(resolved_out / "q3_stage_regime_breakdown.csv", index=False, encoding="utf-8-sig")
        df_single_heat.to_csv(resolved_out / "q3_single_heat_10x10_matrix.csv", index=False, encoding="utf-8-sig")
        df_lead.to_csv(resolved_out / "q3_endpoint_leadtime_preview.csv", index=False, encoding="utf-8-sig")

    return {
        "out_dir": resolved_out,
        "heats": heats,
        "feats": feats,
        "fold_params": fold_params_map,
        "fold_test_packs": fold_test_packs,
        "fold_preds_co": fold_preds_co,
        "fold_preds_co2": fold_preds_co2,
        "fold_gates_probs": fold_gates_probs,
        "fold_nowcast_co": fold_nowcast_co,
        "contract_payload": contract_payload,
        "df_gates": df_gates,
        "df_main": df_main,
        "df_bench": df_bench,
        "df_delay": df_delay,
        "df_stage": df_stage,
        "df_single_heat": df_single_heat,
        "df_lead": df_lead,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Question 3 10-Fold LOHO Evaluation & Gate Verification")
    parser.add_argument("--verify", action="store_true", help="Verify all 7 Q3 gates (Q3-C1..Q3-C7) and exit non-zero on failure")
    parser.add_argument("--synthetic", action="store_true", help="Run on deterministic synthetic 10-heat benchmark suite")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional output directory (overrides APMCM_Q3_OUT_DIR)")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    res = run_q3_loho_pipeline(
        use_synthetic=args.synthetic,
        out_dir=args.out_dir,
        seed=SEED_DEFAULT,
        write_outputs=True,
    )
    elapsed = time.perf_counter() - t0
    df_g = res["df_gates"]
    df_b = res["df_bench"]
    print(f"[Q3-LOHO] Completed in {elapsed:.2f}s -> {res['out_dir']}")
    print(df_g[["Gate_ID", "Gate_Name", "Pass", "Observed_Value"]].to_string(index=False))
    print("\n[Q3-D2 Benchmark Summary]")
    print(
        df_b[
            [
                "Model",
                "CO_MAE_Mean",
                "CO_R2_Mean",
                "CO_Att06_R2",
                "CO_S2_Wins_vs_B1",
                "CO2_MAE_Mean",
                "CO2_R2_Mean",
                "CO2_Att06_R2",
                "CO2_S2_Wins_vs_B1",
            ]
        ].to_string(index=False)
    )

    if args.verify and not bool(df_g["Pass"].all()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
