"""只监听本机的网页。不遥测，不把表格送到外网。"""

from __future__ import annotations

import json
import secrets
import threading
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from flask import Flask, abort, make_response, render_template, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

from mmsel import __version__
from mmsel.errors import UserFacingError, public_fail_text
from mmsel.evidence import dumps_strict
from mmsel.ingest import inspect_xlsx_bytes, join_frames, load_xlsx_sheet_bytes, read_csv_bytes, safe_upload_name
from mmsel.knowledge import COURSE
from mmsel.limits import MAX_FILE_BYTES
from mmsel.render import masked_preview, profile_html, profile_markdown, report_html, report_markdown
from mmsel.roles import suggest_roles
from mmsel.service import analyze, analyze_evaluation, analyze_optimization, profile_only

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demos"
SESSIONS: dict[str, dict] = {}
LOCK = threading.Lock()
CSRF_COOKIE = "mmsel_csrf"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost"}


def _json(payload, status: int = 200):
    response = make_response(dumps_strict(payload), status)
    response.mimetype = "application/json"
    return response


def _loopback_origin(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() in LOOPBACK_HOSTS


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_BYTES
    app.config["PROPAGATE_EXCEPTIONS"] = False

    @app.errorhandler(UserFacingError)
    def _user(exc: UserFacingError):
        return _json({"ok": False, "error": exc.message}, 400)

    @app.errorhandler(413)
    def _too_large(_exc):
        return _json({"ok": False, "error": "文件超过大小上限。"}, 413)

    @app.errorhandler(Exception)
    def _hidden(exc: Exception):
        if isinstance(exc, HTTPException):
            return exc
        if isinstance(exc, UserFacingError):
            return _json({"ok": False, "error": exc.message}, 400)
        app.logger.error("internal failure class=%s", exc.__class__.__name__)
        return _json({"ok": False, "error": public_fail_text(exc)}, 500)

    @app.before_request
    def _guard_request():
        host = (request.host or "").split(":")[0].strip("[]").lower()
        if host not in LOOPBACK_HOSTS:
            return _json({"ok": False, "error": "只接受本机 Host。"}, 403)
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("Origin")
            if origin and not _loopback_origin(origin):
                return _json({"ok": False, "error": "拒绝非本机来源的写入。"}, 403)
            referer = request.headers.get("Referer")
            if referer and not origin and not _loopback_origin(referer):
                return _json({"ok": False, "error": "拒绝非本机引用页的写入。"}, 403)
            cookie = request.cookies.get(CSRF_COOKIE, "")
            header = request.headers.get("X-CSRF-Token", "")
            if not cookie or not header or not secrets.compare_digest(cookie, header):
                return _json({"ok": False, "error": "缺少本机 CSRF 令牌。请从本页打开后再提交。"}, 403)

    @app.after_request
    def _no_store(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        response.headers["X-Frame-Options"] = "DENY"
        if CSRF_COOKIE not in request.cookies:
            response.set_cookie(
                CSRF_COOKIE,
                secrets.token_urlsafe(24),
                httponly=False,
                samesite="Strict",
                secure=False,
                path="/",
            )
        return response

    @app.get("/")
    def index():
        return render_template("index.html", version=__version__)

    @app.get("/api/health")
    def health():
        return _json({"ok": True, "version": __version__, "ai_service": False, "bind": "127.0.0.1"})

    @app.post("/api/upload")
    def upload():
        upload_file = request.files.get("file")
        if upload_file is None:
            raise UserFacingError("没有收到文件。")
        name = safe_upload_name(upload_file.filename or "table")
        payload = upload_file.read()
        encoding = request.form.get("encoding") or ""
        suffix = Path(name).suffix.lower()
        if suffix in {".pkl", ".pickle"}:
            raise UserFacingError("不接收 pickle。")
        if suffix == ".xlsx":
            info = inspect_xlsx_bytes(payload)
            sid = _save({"kind": "xlsx", "name": name, "payload": payload, "frame": None, "info": info})
            return _json({"ok": True, "session_id": sid, "format": "xlsx", "sheets": info["sheets"], "note": info["note"], "stored_name": name})
        if not encoding:
            raise UserFacingError("CSV 必须显式选择编码。")
        frame = read_csv_bytes(payload, encoding)
        sid = _save({"kind": "csv", "name": name, "payload": payload, "encoding": encoding, "frame": frame, "sheet": None})
        return _json({"ok": True, "session_id": sid, "format": "csv", "columns": list(map(str, frame.columns)), "preview": masked_preview(frame, {}, False), "suggestions": suggest_roles(frame), "n_rows": int(len(frame)), "n_columns": int(frame.shape[1]), "stored_name": name})

    @app.post("/api/sheet")
    def choose_sheet():
        body = request.get_json(force=True)
        state = _get(body.get("session_id"))
        if state.get("kind") != "xlsx":
            raise UserFacingError("当前会话不是工作簿。")
        sheet = body.get("sheet")
        frame = load_xlsx_sheet_bytes(state["payload"], sheet)
        state["frame"] = frame
        state["sheet"] = sheet
        others = [{"sheet_name": item["sheet_name"], "role_if_known": "unknown"} for item in state["info"]["sheets"] if item["sheet_name"] != sheet]
        state["other_sheets"] = others
        return _json({"ok": True, "columns": list(map(str, frame.columns)), "preview": masked_preview(frame, {}, False), "suggestions": suggest_roles(frame), "n_rows": int(len(frame)), "selected_sheet": sheet, "not_joined": True})

    @app.post("/api/preview")
    def preview():
        body = request.get_json(force=True)
        state = _require_frame(body.get("session_id"))
        roles = body.get("roles") or {}
        return _json({"ok": True, "preview": masked_preview(state["frame"], roles, bool(body.get("show_raw")))})

    @app.post("/api/profile")
    def profile():
        body = request.get_json(force=True)
        state = _require_frame(body.get("session_id"))
        result = profile_only(state["frame"], body.get("roles") or {}, _meta(state))
        state["profile"] = result["profile"]
        state["roles"] = result["roles"]
        return _json({"ok": True, "profile": result["profile"], "suggestions": result["suggestions"]})

    @app.post("/api/run")
    def run():
        body = request.get_json(force=True)
        state = _require_frame(body.get("session_id"))
        spec = dict(body.get("spec") or {})
        spec["features_confirmed"] = bool(body.get("features_confirmed"))
        result = analyze(state["frame"], body.get("roles") or {}, body.get("task"), spec, _meta(state))
        state["result"] = result
        return _json({"ok": True, **_public_result(result)})

    @app.post("/api/demo/<name>")
    def demo(name: str):
        path = _demo_path(name)
        if path.suffix == ".csv":
            encoding = "gb18030" if "gb18030" in path.name else "utf-8-sig" if "utf8bom" in path.name else "utf-8"
            frame = read_csv_bytes(path.read_bytes(), encoding)
            sid = _save({"kind": "csv", "name": path.name, "encoding": encoding, "frame": frame, "sheet": None, "payload": b""})
            return _json({"ok": True, "session_id": sid, "encoding": encoding, "columns": list(map(str, frame.columns)), "preview": masked_preview(frame, {}, False), "suggestions": suggest_roles(frame), "prepared_roles": _prepared_roles(name, frame), "n_rows": int(len(frame))})
        raise UserFacingError("该示例不是表格。评价和优化示例请用对应按钮。")

    @app.route("/api/demo-json/<name>", methods=["GET", "POST"])
    def demo_json(name: str):
        path = _demo_path(name)
        if path.suffix != ".json":
            raise UserFacingError("不是 JSON 示例。")
        return _json({"ok": True, "payload": json.loads(path.read_text(encoding="utf-8"))})

    @app.post("/api/evaluate")
    def evaluate():
        body = request.get_json(force=True)
        result = analyze_evaluation(body.get("payload") or {})
        sid = _save({"kind": "result", "result": result, "frame": None})
        return _json({"ok": True, "session_id": sid, **_public_result(result)})

    @app.post("/api/optimize")
    def optimize():
        body = request.get_json(force=True)
        result = analyze_optimization(body.get("payload") or {})
        sid = _save({"kind": "result", "result": result, "frame": None})
        return _json({"ok": True, "session_id": sid, **_public_result(result)})

    @app.post("/api/join")
    def join():
        body = request.get_json(force=True)
        state = _get(body.get("session_id"))
        if state.get("kind") != "xlsx":
            raise UserFacingError("只有同一工作簿里已预览的工作表可以申请连接。")
        left = load_xlsx_sheet_bytes(state["payload"], body.get("left_sheet"))
        right = load_xlsx_sheet_bytes(state["payload"], body.get("right_sheet"))
        try:
            merged, report = join_frames(
                left,
                right,
                list(body.get("keys") or []),
                how=body.get("how") or "inner",
                confirm_join=bool(body.get("confirm_join")),
                confirm_inflation=bool(body.get("confirm_inflation")),
            )
        except UserFacingError as exc:
            return _json({"ok": False, "error": exc.message}), 400
        state["frame"] = merged
        state["sheet"] = f"{body.get('left_sheet')}+{body.get('right_sheet')}"
        state["join_report"] = report
        return _json({"ok": True, "report": report, "columns": list(map(str, merged.columns)), "n_rows": int(len(merged)), "preview": masked_preview(merged, {}, False)})

    @app.get("/api/export/<sid>/<kind>")
    def export(sid: str, kind: str):
        state = _get(sid)
        result = state.get("result")
        profile = state.get("profile") or (result or {}).get("profile")
        if kind == "profile-json" and profile:
            return _download_text("profile.json", dumps_strict(profile), "application/json")
        if kind == "profile-md" and profile:
            return _download_text("profile.md", profile_markdown(profile), "text/markdown")
        if kind == "profile-html" and profile:
            return _download_text("profile.html", profile_html(profile), "text/html")
        if result is None:
            raise UserFacingError("还没有可导出的比较结果。")
        if kind == "record-json":
            return _download_text("selection-record.json", dumps_strict(result["record"]), "application/json")
        if kind == "contract-json":
            return _download_text("input-contract.json", dumps_strict(result["contract"]), "application/json")
        if kind == "report-md":
            return _download_text("report.md", report_markdown(result), "text/markdown")
        if kind == "report-html":
            return _download_text("report.html", report_html(result), "text/html")
        raise UserFacingError("未知的导出类型。")

    @app.get("/lectures/<path:filename>")
    def lectures(filename: str):
        if filename.startswith(("/", "\\")) or "\\" in filename or ".." in Path(filename).parts:
            abort(404)
        base = (COURSE / "html").resolve()
        target = (base / filename).resolve()
        if not str(target).startswith(str(base)) or not target.is_file():
            abort(404)
        if target.suffix.lower() not in {".html", ".css"}:
            abort(404)
        return send_from_directory(target.parent, target.name)

    return app


def run_server(host: str, port: int) -> None:
    if host not in {"127.0.0.1", "localhost"}:
        raise SystemExit("只允许绑定 127.0.0.1，不会对公网监听。")
    app = create_app()
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


def _save(data: dict) -> str:
    sid = secrets.token_urlsafe(16)
    data["ts"] = time.time()
    with LOCK:
        if len(SESSIONS) > 12:
            oldest = min(SESSIONS, key=lambda key: SESSIONS[key].get("ts", 0))
            SESSIONS.pop(oldest, None)
        SESSIONS[sid] = data
    return sid


def _get(sid: str) -> dict:
    with LOCK:
        state = SESSIONS.get(sid or "")
    if not state:
        raise UserFacingError("会话不存在或已清理。数据只留在本次进程内存中。")
    return state


def _require_frame(sid: str) -> dict:
    state = _get(sid)
    if state.get("frame") is None:
        raise UserFacingError("还没有选定一张分析表。多工作表不会自动合并。")
    return state


def _meta(state: dict) -> dict:
    sheets = []
    if state.get("info"):
        sheets = [item["sheet_name"] for item in state["info"]["sheets"]]
    return {
        "file_id": "file1",
        "given_name": state.get("name") or "table",
        "format": "xlsx" if state.get("kind") == "xlsx" else "csv",
        "encoding": state.get("encoding"),
        "sheet": state.get("sheet"),
        "sheets": sheets,
        "other_sheets": state.get("other_sheets"),
        "join_report": state.get("join_report"),
        "size_bytes": len(state.get("payload") or b"") or None,
    }


def _public_result(result: dict) -> dict:
    run = result["run"]
    return {
        "explanation": result["explanation"],
        "explanation_banner": result["explanation_banner"],
        "absolute_optimum_claimed": False,
        "ai_service": False,
        "sample_sha256": result.get("sample_sha256"),
        "screening_counts": {
            "eligible": len(result["screening"]["eligible"]),
            "excluded": len(result["screening"]["excluded"]),
            "not_primary": len(result["screening"]["not_considered_as_primary"]),
        },
        "preferences": run.get("preference_cards"),
        "pareto": run.get("pareto"),
        "weighted": run.get("weighted"),
        "candidates": run.get("candidates"),
        "warnings": run.get("warnings"),
        "protocol": run.get("protocol"),
        "split": run.get("split"),
        "ranking_uses_test": run.get("ranking_uses_test"),
        "test_checked_ids": run.get("test_checked_ids"),
        "evaluation_preferences": run.get("preferences"),
        "statement": run.get("statement"),
        "solver_status": run.get("solver_status"),
        "objective": run.get("objective"),
        "solution": run.get("solution"),
        "relaxation": run.get("relaxation"),
        "optimality_gap_vs_relaxation": run.get("optimality_gap_vs_relaxation"),
        "weights_used": run.get("weights_used"),
        "weights_input": run.get("weights_input"),
        "sensitivity": run.get("sensitivity"),
        "ahp": run.get("ahp"),
        "profile_id": None if result.get("profile") is None else result["profile"].get("profile_id"),
    }


def _download_text(name: str, text: str, mime: str):
    return send_file(BytesIO(text.encode("utf-8")), as_attachment=True, download_name=name, mimetype=mime)


def _demo_path(name: str) -> Path:
    mapping = {
        "regression": DEMOS / "regression_mixed.csv",
        "classification": DEMOS / "classification_imbalance.csv",
        "timeseries": DEMOS / "timeseries_daily.csv",
        "clustering": DEMOS / "cluster_blobs.csv",
        "evaluation": DEMOS / "evaluation_matrix.json",
        "ahp_bad": DEMOS / "ahp_inconsistent.json",
        "lp": DEMOS / "lp_feasible.json",
        "milp": DEMOS / "milp_feasible.json",
        "infeasible": DEMOS / "lp_infeasible.json",
    }
    path = mapping.get(name)
    if path is None or not path.is_file():
        raise UserFacingError("没有这个合成示例。")
    return path


def _prepared_roles(name: str, frame: pd.DataFrame) -> dict:
    columns = set(map(str, frame.columns))

    def keep(roles: dict) -> dict:
        return {key: value for key, value in roles.items() if key in columns}

    if name == "regression":
        return keep({"编号": "identifier", "手机": "sensitive", "城市": "feature", "x1": "feature", "x2": "feature", "常数列": "ignore", "分组": "group", "目标": "target"})
    if name == "classification":
        return keep({"编号": "identifier", "x1": "feature", "x2": "feature", "城市": "feature", "类别": "target"})
    if name == "timeseries":
        return keep({"日期": "time", "分组": "ignore", "目标": "target"})
    if name == "clustering":
        return keep({"x": "feature", "y": "feature", "编号": "identifier"})
    return {}


def _json_frame_guard(frame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise UserFacingError("内部表无效。")
    return frame
