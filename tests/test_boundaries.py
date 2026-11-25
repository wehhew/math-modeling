"""对抗审查补上的失败边界。不是再跑一遍成功示例。"""

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mmsel.budget import run_bounded
from mmsel.errors import UserFacingError
from mmsel.evaluation import run_evaluation
from mmsel.evidence import dumps_strict
from mmsel.ingest import guard_xlsx_archive, safe_upload_name
from mmsel.models import make_estimator
from mmsel.optimize import run_optimization
from mmsel.profile_build import build_profile
from mmsel.render import profile_html
from mmsel.service import analyze
from mmsel.web import create_app

ROOT = Path(__file__).resolve().parents[1]


def _sleep(seconds):
    time.sleep(seconds)
    return "done"


def test_per_candidate_timeout_actually_stops():
    started = time.perf_counter()
    kind, payload = run_bounded(_sleep, 0.4, args=(2,))
    elapsed = time.perf_counter() - started
    assert kind == "timeout"
    assert payload is None
    assert elapsed < 1.6
    forest = make_estimator("forest_reg", 1)
    assert forest.n_jobs == 1


def test_timeseries_rejects_panel_duplicates_and_irregular_gaps():
    days = pd.date_range("2024-01-01", periods=40, freq="D")
    base = pd.DataFrame({"日期": days.strftime("%Y-%m-%d"), "目标": np.linspace(1, 5, 40), "分组": ["A", "B"] * 20})
    roles = {"日期": "time", "目标": "target", "分组": "group"}
    with pytest.raises(UserFacingError) as blocked:
        analyze(base, roles, "time_series", {"features_confirmed": True, "acknowledge_conflict": True}, {"format": "csv", "given_name": "panel.csv"})
    assert "确认" in blocked.value.message
    duplicated = base.drop(columns=["分组"]).copy()
    duplicated.loc[3, "日期"] = duplicated.loc[2, "日期"]
    with pytest.raises(UserFacingError) as dup:
        analyze(duplicated, {"日期": "time", "目标": "target"}, "time_series", {"features_confirmed": True}, {"format": "csv", "given_name": "dup.csv"})
    assert "重复" in dup.value.message
    irregular = base.drop(columns=["分组"]).copy()
    irregular.loc[10, "日期"] = "2024-02-15"
    with pytest.raises(UserFacingError) as gap:
        analyze(irregular, {"日期": "time", "目标": "target"}, "time_series", {"features_confirmed": True}, {"format": "csv", "given_name": "gap.csv"})
    assert "不规则" in gap.value.message


def test_timeseries_train_lags_do_not_change_when_test_target_changes():
    days = pd.date_range("2024-01-01", periods=48, freq="D")
    y = np.linspace(0, 4, 48) + np.sin(np.arange(48) / 3)
    frame = pd.DataFrame({"日期": days.strftime("%Y-%m-%d"), "目标": y})
    spec = {"features_confirmed": True, "seed": 1, "budget_sec": 20, "models": ["lag_ridge", "naive"]}
    first = analyze(frame, {"日期": "time", "目标": "target"}, "time_series", spec, {"format": "csv", "given_name": "ts.csv"})
    poisoned = frame.copy()
    poisoned.loc[40:, "目标"] = 10_000
    second = analyze(poisoned, {"日期": "time", "目标": "target"}, "time_series", spec, {"format": "csv", "given_name": "ts.csv"})
    assert first["run"]["lag_audit"]["train_sees_test_index"] is False
    a = next(item for item in first["run"]["candidates"] if item["id"] == "lag_ridge")
    b = next(item for item in second["run"]["candidates"] if item["id"] == "lag_ridge")
    assert a["validation_scores"] == pytest.approx(b["validation_scores"])


def test_feature_filter_uses_train_only():
    n = 200
    codes = ["甲"] * 100 + ["乙"] * 60 + [f"新{i}" for i in range(40)]
    frame = pd.DataFrame(
        {
            "日期": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "码": codes,
            "x": np.linspace(0, 1, n),
            "目标": np.linspace(0, 3, n),
        }
    )
    result = analyze(
        frame,
        {"日期": "time", "码": "feature", "x": "feature", "目标": "target"},
        "regression",
        {"features_confirmed": True, "split_mode": "time", "seed": 1, "budget_sec": 20, "models": ["ridge"]},
        {"format": "csv", "given_name": "card.csv"},
    )
    assert "码" in result["run"]["features"]


def test_zip_bomb_xss_path_and_strict_json():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/workbook.xml", b"\0" * 1_200_000)
    with pytest.raises(UserFacingError) as bomb:
        guard_xlsx_archive(buffer.getvalue())
    assert "压缩" in bomb.value.message
    assert safe_upload_name(r"..\..\Windows\system.ini") == "system.ini"
    assert safe_upload_name("../../etc/passwd.csv") == "passwd.csv"
    frame = pd.DataFrame({"<script>alert(1)</script>": [1.0, 2.0, 3.0], "目标": [1.0, 2.0, 4.0]})
    profile = build_profile(frame, roles={"<script>alert(1)</script>": "feature", "目标": "target"})
    html = profile_html(profile)
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    text = dumps_strict({"nan": float("nan"), "inf": float("inf")})
    assert "NaN" not in text and "Infinity" not in text


def test_loopback_csrf_and_host(client):
    denied = client.post("/api/demo/regression")
    assert denied.status_code == 403
    evil = post(client, "/api/health", headers={"Origin": "http://evil.example"})
    assert evil.status_code == 403
    foreign_host = client.get("/api/health", headers={"Host": "evil.example"})
    assert foreign_host.status_code == 403
    missing = client.get("/lectures/../../README.md")
    assert missing.status_code == 404


def test_evaluation_constant_and_negative_cost():
    payload = {
        "alternatives": ["甲", "乙"],
        "criteria": [
            {"name": "全零", "direction": "cost", "weight": 5},
            {"name": "收益", "direction": "benefit", "weight": 1},
        ],
        "matrix": [[0, 3], [0, 9]],
    }
    result = run_evaluation(payload)
    assert result["excluded_constant_criteria"] == ["全零"]
    assert result["preferences"]["user_weight_topsis"][0]["alternative"] == "乙"
    signed = run_evaluation(
        {
            "alternatives": ["甲", "乙"],
            "criteria": [
                {"name": "成本", "direction": "cost", "weight": 1},
                {"name": "收益", "direction": "benefit", "weight": 0},
            ],
            "matrix": [[-5, 1], [-1, 1]],
        }
    )
    assert signed["preferences"]["user_weight_topsis"][0]["alternative"] == "甲"
    assert signed["weights_input"] != signed["weights_used"] or abs(sum(signed["weights_input"]) - 1) < 1e-9


def test_lp_maximize_sign_bounds_and_unproven():
    solved = run_optimization(
        {
            "sense": "maximize",
            "variables": [
                {"name": "x", "type": "continuous", "lb": 0},
                {"name": "y", "type": "continuous", "lb": 0},
            ],
            "objective": {"x": 3, "y": 5},
            "constraints": [{"coefs": {"x": 1, "y": 1}, "sense": "<=", "rhs": 4}],
            "time_limit_sec": 5,
        }
    )
    assert solved["proven_optimal"] is True
    assert solved["objective"] == pytest.approx(20)
    assert solved["objective"] > 0
    assert solved["solution"]["y"] == pytest.approx(4)
    with pytest.raises(UserFacingError):
        run_optimization(
            {
                "sense": "minimize",
                "variables": [{"name": "x", "type": "integer", "lb": 3, "ub": 1}],
                "objective": {"x": 1},
                "constraints": [],
            }
        )
    rng = np.random.default_rng(0)
    n = 80
    names = [f"x{i}" for i in range(n)]
    timeout = run_optimization(
        {
            "sense": "maximize",
            "variables": [{"name": name, "type": "binary"} for name in names],
            "objective": {name: 1 for name in names},
            "constraints": [
                {"coefs": {name: float(coef) for name, coef in zip(names, row)}, "sense": "<=", "rhs": float(n / 5)}
                for row in rng.random((30, n))
            ],
            "time_limit_sec": 0.001,
        }
    )
    assert timeout["proven_optimal"] is False
    assert timeout["objective"] is None
    assert timeout["candidates"][0]["origin"] == "未证明最优"


def test_clustering_does_not_cross_rank_and_launcher_pins_python():
    frame = pd.read_csv(ROOT / "demos" / "cluster_blobs.csv")
    result = analyze(
        frame,
        {"编号": "identifier", "x": "feature", "y": "feature"},
        "clustering",
        {"features_confirmed": True, "seed": 2},
        {"format": "csv", "given_name": "clu.csv"},
    )
    assert result["run"]["candidates"]
    assert all(item["rank_eligible"] is False for item in result["run"]["candidates"])
    assert any(item["status"] == "ran" for item in result["run"]["candidates"])
    assert any("不是已验证" in (item["notes"] or "") or "不和其他" in (item["notes"] or "") or "不能和" in (item["notes"] or "") for item in result["run"]["candidates"])
    bat = (ROOT / "启动本地工具.bat").read_text(encoding="utf-8")
    assert "call :pick_py 3.12" in bat and "call :pick_py 3.11" in bat and "call :pick_py 3.10" in bat
    assert "py -%1" in bat
    assert "uv python find" in bat
    assert "py -3 -m" not in bat
    assert '"%PYEXE%" tools\\launch_install.py' in bat
    assert "for /f" not in bat.lower() or "%~dp0" not in "\n".join(
        line for line in bat.splitlines() if line.lower().lstrip().startswith("for ")
    )


def post(client, url, **kwargs):
    client.get("/")
    cookie = client.get_cookie("mmsel_csrf")
    assert cookie is not None
    headers = dict(kwargs.pop("headers", {}))
    headers["X-CSRF-Token"] = cookie.value
    return client.post(url, headers=headers, **kwargs)


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()
