"""
Offline Pytest Contract & Physics Suite for Question 3 (`src/q3`).

Runs purely on `make_synthetic_q3_heats(seed=2026)` with zero external `.npz`
files or forbidden packages (`sklearn`, `torch`, `matplotlib`).
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.q3 import COMMON_WL_EXPECTED, EXPECTED_TAGS, SEED_DEFAULT
from src.q3.causal_features import (
    extract_heat_causal_features,
    extract_prefix_causal_features,
    verify_prefix_causality,
)
from src.q3.data_contract import Q3HeatData, make_synthetic_q3_heats
from src.q3.delay_contract import (
    build_aligned_targets,
    export_delay_contract_json,
    fit_fold_delay_params,
)
from src.q3.models_q3 import MODEL_SPECS, fit_m4_causal_sg_moe
from src.q3.run_q3_loho import run_q3_loho_pipeline


def test_package_constants_and_synthetic_contract() -> None:
    assert SEED_DEFAULT == 2026
    assert len(EXPECTED_TAGS) == 10
    assert COMMON_WL_EXPECTED.shape == (1360,)
    heats = make_synthetic_q3_heats(seed=SEED_DEFAULT)
    assert [h.tag for h in heats] == EXPECTED_TAGS
    att01 = heats[0]
    assert float(np.max(att01.co)) > 50.0
    assert float(np.max(att01.co2)) > 20.0
    assert any(h.has_reblow and np.any(h.segment_id == 1) for h in heats)


def test_delay_contract_monotonicity_and_right_censoring(tmp_path: Path) -> None:
    heats = make_synthetic_q3_heats(seed=SEED_DEFAULT)
    params = fit_fold_delay_params(heats[:9], mode="dynamic_fopdt")
    assert params.V_eff > 0.0

    flows = np.array([2.0, 2.4, 3.5, 4.74, 5.5], dtype=np.float64)
    taus = params.tau_eff_at_flow(flows)
    assert np.all(np.diff(taus) < 0.0), f"Expected d(tau)/d(Q_O2) < 0, got {taus}"

    # Att07 has reblow segment_id == 1
    att07 = heats[6]
    pack = build_aligned_targets(att07, params, mode="dynamic_fopdt")
    assert np.any(pack.right_censored_mask)
    assert np.all(np.isnan(pack.y_co_aligned[pack.right_censored_mask]))
    assert np.all(np.isnan(pack.y_co2_aligned[pack.right_censored_mask]))
    assert not np.any(pack.train_valid_mask & pack.right_censored_mask)
    assert np.all(pack.tau_s[att07.segment_id == 1] == 0.0)

    pack_nolag = build_aligned_targets(att07, params, mode="no_lag")
    assert np.all(pack_nolag.tau_s == 0.0)

    out_json = tmp_path / "contract.json"
    payload = export_delay_contract_json({h.tag: params for h in heats}, heats, out_json)
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["V_eff"] > 0.0
    assert len(payload["fold_params"]) == 10


def test_prefix_causality_and_m4_online_equivalence() -> None:
    heats = make_synthetic_q3_heats(seed=SEED_DEFAULT)
    for idx in (0, 4, 5, 6):
        res = verify_prefix_causality(heats[idx], n_cuts=15, seed=SEED_DEFAULT)
        assert res["passed"], f"Feature causality failed for {heats[idx].tag}: {res}"

    feats = [extract_heat_causal_features(h) for h in heats]
    params = fit_fold_delay_params(heats[1:], mode="dynamic_fopdt")
    pk_tr = [build_aligned_targets(h, params, mode="dynamic_fopdt") for h in heats[1:]]
    m4 = fit_m4_causal_sg_moe(heats[1:], feats[1:], pk_tr, target="co", seed=SEED_DEFAULT)

    # End-to-end truncation invariance & online step parity on Att06 (index 5)
    att06 = heats[5]
    full_b = feats[5]
    full_pred, full_g = m4.predict_bundle(full_b)
    assert float(np.min(full_pred)) >= 0.0

    for end in (1, 120, 450, att06.n_rows):
        sub_b = extract_prefix_causal_features(
            att06.spec_aligned_net[:end],
            att06.common_wl,
            att06.t_phys_seg[:end],
            att06.segment_id[:end],
        )
        sub_pred, _ = m4.predict_bundle(sub_b)
        assert float(np.max(np.abs(sub_pred - full_pred[:end]))) < 1e-11

    # Online step-by-step equivalence & latency
    t0 = time.perf_counter()
    prev_g = None
    prev_t = None
    prev_seg = None
    online_preds = np.empty(att06.n_rows, dtype=np.float64)
    for k in range(att06.n_rows):
        yp_k, prev_g = m4.predict_online_step(
            full_b.X_spec[k],
            float(full_b.t_seg[k]),
            int(full_b.segment_id[k]),
            float(full_b.rel_envelope[k]),
            prev_g,
            prev_t,
            prev_seg,
        )
        online_preds[k] = yp_k
        prev_t = float(full_b.t_seg[k])
        prev_seg = int(full_b.segment_id[k])
    ms_per_frame = 1000.0 * (time.perf_counter() - t0) / float(att06.n_rows)
    assert float(np.max(np.abs(online_preds - full_pred))) < 1e-11
    assert ms_per_frame < 2.0

    # Zero test group ID invariance check
    fake_group_heat = Q3HeatData(
        **{**att06.__dict__, "group": "XX"}
    )
    fake_b = extract_heat_causal_features(fake_group_heat)
    fake_pred, fake_g = m4.predict_bundle(fake_b)
    assert float(np.max(np.abs(fake_pred - full_pred))) < 1e-12
    assert float(np.max(np.abs(fake_g - full_g))) < 1e-12


def test_full_synthetic_loho_pipeline_and_gates(tmp_path: Path, monkeypatch) -> None:
    assert len(MODEL_SPECS) == 12
    out_dir = tmp_path / "q3_out"
    monkeypatch.setenv("APMCM_Q3_OUT_DIR", str(out_dir))

    res = run_q3_loho_pipeline(
        use_synthetic=True,
        out_dir=None,
        seed=SEED_DEFAULT,
        write_outputs=True,
    )
    assert res["out_dir"] == out_dir

    expected_files = (
        "q3_gates_acceptance_report.csv",
        "q3_loho_all10_main_metrics.csv",
        "q3_d2_model_benchmark_summary.csv",
        "q3_delay_alignment_ablation.csv",
        "q3_stage_regime_breakdown.csv",
        "q3_single_heat_10x10_matrix.csv",
        "q3_endpoint_leadtime_preview.csv",
        "q3_delay_contract_fallback.json",
    )
    for fn in expected_files:
        fpath = out_dir / fn
        assert fpath.is_file(), f"Missing output deliverable: {fpath}"
        if fn.endswith(".csv"):
            df = pd.read_csv(fpath, encoding="utf-8-sig")
            assert not df.empty
            assert not bool(df.isna().any().any()), f"Unexpected NaN in {fn}"
            num = df.select_dtypes(include=["number"])
            if not num.empty:
                assert not bool(np.isinf(num.to_numpy(dtype=np.float64)).any()), f"Inf in {fn}"

    df_gates = res["df_gates"]
    assert len(df_gates) == 7
    assert bool(df_gates["Pass"].all()), f"Not all synthetic gates passed:\n{df_gates}"

    df_main = res["df_main"]
    assert df_main["Tag"].tolist() == EXPECTED_TAGS
    assert len(res["df_single_heat"]) == 100
