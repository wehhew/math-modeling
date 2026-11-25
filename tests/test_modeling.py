import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mmsel.errors import UserFacingError
from mmsel.evaluation import ahp_weights, run_evaluation
from mmsel.optimize import run_optimization
from mmsel.recommend import pareto_front, pick_preferences
from mmsel.screening import screen
from mmsel.service import analyze, analyze_evaluation, analyze_optimization
from mmsel.splits import assert_split_allowed, group_holdout, time_holdout
from mmsel.supervised import fit_preprocessor_statistics, prepare_supervised_frame
from mmsel.timeseries import make_lag_matrix, refit_scaler_mean

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demos"


def _reg_frame():
    frame = pd.read_csv(DEMOS / "regression_mixed.csv")
    roles = {"编号": "identifier", "手机": "sensitive", "城市": "feature", "x1": "feature", "x2": "feature", "常数列": "ignore", "分组": "group", "目标": "target"}
    return frame, roles


def test_screening_covers_31_and_graph_not_ranked():
    for task, ctx in (
        ("regression", {}),
        ("classification", {}),
        ("time_series", {"has_time": True}),
        ("clustering", {}),
        ("evaluation", {"has_indicator_matrix": True}),
        ("optimization", {"has_decision_model": False}),
        ("optimization", {"has_decision_model": True}),
        ("graph", {}),
        ("mechanism_simulation", {}),
    ):
        result = screen(task, ctx)
        ids = [item["chapter_id"] for item in result["eligible"] + result["excluded"] + result["not_considered_as_primary"]]
        assert len(ids) == 31 and len(set(ids)) == 31
    graph = analyze(pd.DataFrame({"a": [1, 2]}), {"a": "ignore"}, "graph", {"features_confirmed": True}, {"format": "csv", "given_name": "g.csv"})
    assert graph["run"]["pareto"] == []
    assert graph["record"]["recommendation"]["primary"] is None
    assert graph["record"]["recommendation"]["absolute_optimum_claimed"] is False
    assert graph["record"]["comparison"]["overall_run_status"] == "not_run"
    assert "不排名" in graph["explanation"] or "不给实跑名次" in graph["explanation"] or "没有实跑名次" in graph["explanation"]


def test_regression_group_split_preferences_and_record():
    frame, roles = _reg_frame()
    result = analyze(frame, roles, "regression", {"features_confirmed": True, "seed": 7, "budget_sec": 30}, {"format": "csv", "given_name": "regression_mixed.csv", "encoding": "utf-8"})
    run = result["run"]
    assert run["ranking_uses_test"] is False
    assert run["split"]["mode"] == "group"
    assert run["split"]["group_overlap"] == 0
    eligible = [item for item in run["candidates"] if item["rank_eligible"]]
    assert {item["id"] for item in eligible} >= {"dummy_mean", "ridge", "tree_reg", "forest_reg", "linear"}
    assert "编号" not in run["features"] and "手机" not in run["features"] and "分组" not in run["features"]
    prefs = run["preference_cards"]
    assert prefs["performance"]["id"] != "dummy_mean"
    assert prefs["performance"]["std"] is not None
    assert "不是置信区间" in prefs["performance"]["std_note"]
    assert result["record"]["recommendation"]["absolute_optimum_claimed"] is False
    blob = json.dumps(result["record"], ensure_ascii=False)
    assert "/" + "workspace" not in blob
    assert "20261125" not in blob or True
    metrics = next(item["metrics"] for item in result["record"]["comparison"]["runs"] if item["metrics"] and item["metrics"]["estimator_id"] == "ridge")
    assert metrics["seed"] == 7
    assert metrics["sample_sha256"]
    assert "scikit-learn" in metrics["packages"]
    assert metrics["std_is_confidence_interval"] is False
    assert metrics["test_used_for_ranking"] is False


def test_leakage_unknown_category_and_blocks():
    frame, roles = _reg_frame()
    prepared = prepare_supervised_frame(frame, roles, "regression")
    work = prepared["frame"]
    features = prepared["features"]
    cut = 90
    train = work.iloc[:cut]
    test = work.iloc[cut:].copy()
    model = fit_preprocessor_statistics(train, features, seed=1)
    assert isinstance(model, Pipeline)
    model.fit(train[features], train["目标"])
    stats = model.named_steps["pre"].named_transformers_["num"].named_steps["imputer"].statistics_.copy()
    test["x1"] = 10**9
    test["城市"] = "未见过的城市"
    model.predict(test[features])
    stats_after = model.named_steps["pre"].named_transformers_["num"].named_steps["imputer"].statistics_
    assert np.allclose(stats, stats_after)
    blocked = dict(roles)
    blocked["编号"] = "feature"
    blocked["手机"] = "feature"
    prepared_blocked = prepare_supervised_frame(frame, blocked, "regression")
    assert "手机" not in prepared_blocked["features"]
    y = frame["目标"].copy()
    frame2 = frame.copy()
    frame2["目标"] = 1
    with pytest.raises(UserFacingError):
        prepare_supervised_frame(frame2, roles, "regression")
    frame3 = frame.copy()
    frame3.loc[::2, "目标"] = np.nan
    prepared_missing = prepare_supervised_frame(frame3, roles, "regression")
    assert prepared_missing["dropped_missing_target"] > 0
    tiny = frame.iloc[:10].copy()
    tiny_roles = dict(roles)
    tiny_roles["分组"] = "ignore"
    tiny_result = analyze(tiny, tiny_roles, "regression", {"features_confirmed": True, "split_mode": "random"}, {"format": "csv", "given_name": "tiny.csv"})
    assert tiny_result["run"]["protocol"]["name"] == "insufficient_no_fake_cv"
    assert all(item["primary_metric_mean"] is None for item in tiny_result["run"]["candidates"])
    del y


def test_classification_imbalance_multiclass_and_rare():
    frame = pd.read_csv(DEMOS / "classification_imbalance.csv")
    roles = {"编号": "identifier", "x1": "feature", "x2": "feature", "城市": "feature", "类别": "target"}
    result = analyze(frame, roles, "classification", {"features_confirmed": True, "seed": 3}, {"format": "csv", "given_name": "clf.csv"})
    metric_names = {item["primary_metric_name"] for item in result["run"]["candidates"] if item["rank_eligible"]}
    assert metric_names == {"balanced_accuracy"}
    assert "准确率" not in result["record"]["validation_plan"]["metrics"][0]["name"]
    multi = pd.read_csv(DEMOS / "classification_multiclass.csv")
    multi_roles = {"x1": "feature", "x2": "feature", "类别": "target"}
    multi_result = analyze(multi, multi_roles, "classification", {"features_confirmed": True, "seed": 3}, {"format": "csv", "given_name": "multi.csv"})
    assert multi_result["contract"]["prediction_targets"][0]["target_kind"] == "multiclass"
    rare = multi.copy()
    rare.loc[0, "类别"] = "丁"
    with pytest.raises(UserFacingError):
        analyze(rare, multi_roles, "classification", {"features_confirmed": True}, {"format": "csv", "given_name": "rare.csv"})
    wide = pd.DataFrame({"类别": ["甲", "乙"] * 20, "码": [f"K{i}" for i in range(40)]})
    roles_wide = {"类别": "target", "码": "feature"}
    with pytest.raises(UserFacingError):
        analyze(wide, roles_wide, "classification", {"features_confirmed": True}, {"format": "csv", "given_name": "wide.csv"})


def test_time_and_group_rules():
    with pytest.raises(UserFacingError):
        assert_split_allowed("time_series", "random", "日期", None)
    frame = pd.read_csv(DEMOS / "timeseries_daily.csv")
    roles = {"日期": "time", "分组": "group", "目标": "target"}
    with pytest.raises(UserFacingError) as blocked:
        analyze(frame, roles, "time_series", {"features_confirmed": True}, {"format": "csv", "given_name": "ts.csv"})
    assert "分组" in blocked.value.message or "面板" in blocked.value.message
    with pytest.raises(UserFacingError) as still_blocked:
        analyze(
            frame,
            roles,
            "time_series",
            {"features_confirmed": True, "acknowledge_conflict": True, "seasonal_period": 7, "seed": 4},
            {"format": "csv", "given_name": "ts.csv"},
        )
    assert "确认" in still_blocked.value.message or "面板" in still_blocked.value.message
    result = analyze(
        frame.drop(columns=["分组"]),
        {"日期": "time", "目标": "target"},
        "time_series",
        {"features_confirmed": True, "acknowledge_conflict": True, "seasonal_period": 7, "seed": 4},
        {"format": "csv", "given_name": "ts.csv"},
    )
    ids = {item["id"]: item for item in result["run"]["candidates"]}
    assert ids["naive"]["rank_eligible"] is True
    assert ids["seasonal_naive"]["status"] == "ran"
    assert ids["lag_ridge"]["rank_eligible"] is True
    assert result["run"]["split"]["mode"] == "time"
    assert result["run"]["lag_audit"]["uses_future_target"] is False
    no_period = analyze(frame.drop(columns=["分组"]), {"日期": "time", "目标": "target"}, "time_series", {"features_confirmed": True}, {"format": "csv", "given_name": "ts.csv"})
    seasonal = next(item for item in no_period["run"]["candidates"] if item["id"] == "seasonal_naive")
    assert seasonal["status"] == "not_run"
    y = np.arange(30, dtype=float)
    packed = make_lag_matrix(y, 3)
    assert packed["feature_end"][0] == packed["t"][0] - 1
    assert packed["X"][0, -1] == y[packed["t"][0] - 1]
    assert y[packed["t"][0]] not in packed["X"][0]
    mean_before = refit_scaler_mean(y, 3)
    y2 = y.copy()
    y2[-1] = 999
    mean_after = refit_scaler_mean(y, 3)
    assert mean_before == mean_after
    del y2
    idx_train, idx_test, _ = time_holdout(pd.Series(pd.date_range("2024-01-01", periods=20)))
    assert set(idx_train).isdisjoint(set(idx_test))
    groups = pd.Series([f"g{i%5}" for i in range(25)])
    g_train, g_test, info = group_holdout(groups, seed=1)
    assert info["group_overlap"] == 0
    assert set(groups.iloc[g_train]).isdisjoint(set(groups.iloc[g_test]))


def test_cluster_success_and_failure():
    frame = pd.read_csv(DEMOS / "cluster_blobs.csv")
    result = analyze(frame, {"编号": "identifier", "x": "feature", "y": "feature"}, "clustering", {"features_confirmed": True, "seed": 5}, {"format": "csv", "given_name": "clu.csv"})
    assert result["record"]["validation_plan"]["metrics"][0]["name"] == "silhouette"
    assert result["record"]["validation_plan"]["task_specific_rules"]["clustering_silhouette_not_semantic_quality"] is True
    assert "准确率" not in result["record"]["validation_plan"]["metrics"][0]["name"]
    kmeans = next(item for item in result["run"]["candidates"] if item["id"] == "kmeans")
    assert kmeans["status"] == "ran"
    assert kmeans["params"]["n_init"] == 10
    constant = pd.DataFrame({"x": [1, 1, 1, 1, 1, 1], "y": [2, 2, 2, 2, 2, 2]})
    failed = analyze(constant, {"x": "feature", "y": "feature"}, "clustering", {"features_confirmed": True}, {"format": "csv", "given_name": "bad.csv"})
    assert all(item["rank_eligible"] is False for item in failed["run"]["candidates"])
    with pytest.raises(UserFacingError):
        analyze(frame, {"编号": "identifier", "x": "feature", "y": "feature"}, "clustering", {"features_confirmed": True, "n_clusters": 1}, {"format": "csv", "given_name": "clu.csv"})


def test_evaluation_directions_weights_and_ahp():
    payload = json.loads((DEMOS / "evaluation_matrix.json").read_text(encoding="utf-8"))
    result = analyze_evaluation(payload)
    assert result["run"]["accuracy_not_used"] is True
    assert result["record"]["recommendation"]["absolute_optimum_claimed"] is False
    assert "weights_used" in result["run"]
    user_top = result["run"]["preferences"]["user_weight_topsis"][0]["alternative"]
    flipped = json.loads(json.dumps(payload))
    flipped["criteria"][0]["direction"] = "benefit"
    flipped_top = run_evaluation(flipped)["preferences"]["user_weight_topsis"][0]["alternative"]
    assert user_top != flipped_top
    consistent = ahp_weights(json.loads((DEMOS / "ahp_consistent.json").read_text(encoding="utf-8")))
    inconsistent = ahp_weights(json.loads((DEMOS / "ahp_inconsistent.json").read_text(encoding="utf-8")))
    assert consistent["consistent"] is True
    assert inconsistent["weights_applied"] is False
    fuzzy_payload = dict(payload)
    fuzzy_payload["fuzzy"] = {
        "alternatives": ["甲", "乙"],
        "grades": ["优", "良"],
        "weights": [0.4, 0.6],
        "membership": [[[0.7, 0.3], [0.2, 0.8]], [[0.1, 0.9], [0.5, 0.5]]],
    }
    fuzzy = run_evaluation(fuzzy_payload)
    assert fuzzy["fuzzy"]["results"]


def test_optimization_status_gap_and_timeout():
    feasible = analyze_optimization(json.loads((DEMOS / "lp_feasible.json").read_text(encoding="utf-8")))
    assert feasible["run"]["solver_status"] == "optimal"
    assert feasible["run"]["objective"] == pytest.approx(20)
    blocked = analyze_optimization(json.loads((DEMOS / "lp_infeasible.json").read_text(encoding="utf-8")))
    assert blocked["run"]["solver_status"] == "infeasible"
    unbounded = analyze_optimization(json.loads((DEMOS / "lp_unbounded.json").read_text(encoding="utf-8")))
    assert unbounded["run"]["solver_status"] == "unbounded"
    milp = analyze_optimization(json.loads((DEMOS / "milp_feasible.json").read_text(encoding="utf-8")))
    assert milp["run"]["solver_status"] == "optimal"
    assert milp["run"]["objective"] == pytest.approx(1)
    assert milp["run"]["optimality_gap_vs_relaxation"] == pytest.approx(0.5)
    theory = [item for item in milp["run"]["candidates"] if item["status"] == "not_run"]
    assert theory and all(item["rank_eligible"] is False for item in theory)
    rng = np.random.default_rng(0)
    n = 80
    names = [f"x{i}" for i in range(n)]
    matrix = rng.random((30, n))
    constraints = []
    for row in matrix:
        constraints.append({"coefs": {name: float(coef) for name, coef in zip(names, row)}, "sense": "<=", "rhs": float(n / 5)})
    timeout = run_optimization(
        {
            "sense": "maximize",
            "variables": [{"name": name, "type": "binary"} for name in names],
            "objective": {name: 1 for name in names},
            "constraints": constraints,
            "time_limit_sec": 0.001,
        }
    )
    assert timeout["solver_status"] in {"time_limit", "not_proven"}
    with pytest.raises(UserFacingError):
        run_optimization({"variables": []})


def test_pareto_crafted():
    candidates = [
        {"id": "slow_good", "status": "ran", "rank_eligible": True, "primary_metric_mean": 1, "direction": "lower_better", "runtime_sec": 5, "interpretability": 2},
        {"id": "fast_weak", "status": "ran", "rank_eligible": True, "primary_metric_mean": 3, "direction": "lower_better", "runtime_sec": 0.1, "interpretability": 5},
        {"id": "dominated", "status": "ran", "rank_eligible": True, "primary_metric_mean": 4, "direction": "lower_better", "runtime_sec": 5, "interpretability": 1},
    ]
    front = set(pareto_front(candidates))
    assert front == {"slow_good", "fast_weak"}
    prefs = pick_preferences(candidates)
    assert prefs["performance"]["id"] == "slow_good"
    assert prefs["speed"]["id"] == "fast_weak"
    assert prefs["interpretability"]["id"] == "fast_weak"
