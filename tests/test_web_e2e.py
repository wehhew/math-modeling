import json
from io import BytesIO
from pathlib import Path

import pytest

from mmsel.web import create_app

ROOT = Path(__file__).resolve().parents[1]


def create_client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture()
def client():
    return create_client()


def post(client, url, **kwargs):
    client.get("/")
    cookie = client.get_cookie("mmsel_csrf")
    assert cookie is not None
    headers = dict(kwargs.pop("headers", {}))
    headers["X-CSRF-Token"] = cookie.value
    return client.post(url, headers=headers, **kwargs)


def test_ui_demo_profile_run_export(client):
    loaded = post(client, "/api/demo/regression")
    assert loaded.status_code == 200
    body = loaded.get_json()
    assert body["prepared_roles"]["目标"] == "target"
    assert any(row.get("手机") == "已遮蔽" for row in body["preview"])
    sid = body["session_id"]
    profile = post(client, "/api/profile", json={"session_id": sid, "roles": body["prepared_roles"]})
    assert profile.status_code == 200
    profile_body = profile.get_json()
    assert profile_body["profile"]["schema_version"] == 1
    assert "P13800000000" not in json.dumps(profile_body["profile"], ensure_ascii=False)
    run = post(
        client,
        "/api/run",
        json={
            "session_id": sid,
            "task": "regression",
            "roles": body["prepared_roles"],
            "features_confirmed": True,
            "spec": {"seed": 11, "budget_sec": 30},
        },
    )
    assert run.status_code == 200
    result = run.get_json()
    assert result["ranking_uses_test"] is False
    assert len([item for item in result["candidates"] if item["rank_eligible"]]) >= 3
    assert result["preferences"]["performance"]
    assert result["ai_service"] is False
    assert "不是大模型" in result["explanation"]
    exported = client.get(f"/api/export/{sid}/record-json")
    assert exported.status_code == 200
    record = json.loads(exported.data.decode("utf-8"))
    assert record["human_review"]["ai_sole_judgment_forbidden"] is True
    assert "/" + "workspace" not in exported.data.decode("utf-8")
    page = client.get("/")
    assert "绝对最优" in page.get_data(as_text=True)
    lectures = client.get("/lectures/index.html")
    assert lectures.status_code == 200
    assert "层次分析法" in lectures.get_data(as_text=True)


def test_server_refuses_public_bind():
    from mmsel.web import run_server

    with pytest.raises(SystemExit):
        run_server("0.0.0.0", 9)


def test_error_hides_traceback(client):
    response = post(client, "/api/run", json={"session_id": "missing", "task": "regression", "roles": {}, "features_confirmed": True})
    text = response.get_data(as_text=True)
    assert response.status_code == 400
    assert "Traceback" not in text
    assert "File \"" not in text


def test_workbook_not_autojoined(client):
    payload = (ROOT / "demos" / "workbook.xlsx").read_bytes()
    response = post(client, "/api/upload", data={"file": (BytesIO(payload), "workbook.xlsx"), "encoding": "utf-8"})
    body = response.get_json()
    assert response.status_code == 200
    assert len(body["sheets"]) == 2
    chosen = post(client, "/api/sheet", json={"session_id": body["session_id"], "sheet": "字典"})
    assert chosen.status_code == 200
    assert chosen.get_json()["not_joined"] is True
