"""命令行入口，与网页使用同一套核心。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mmsel.errors import UserFacingError
from mmsel.ingest import load_table_path
from mmsel.render import profile_html, profile_markdown, report_html, report_markdown
from mmsel.service import analyze, analyze_evaluation, analyze_optimization, profile_only


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地数模画像与算法选型")
    sub = parser.add_subparsers(dest="command", required=True)

    profile = sub.add_parser("profile", help="只做画像")
    _add_table_args(profile)
    profile.add_argument("--roles-json", required=True, help="列角色 JSON 对象")
    profile.add_argument("--out", required=True)

    run = sub.add_parser("run", help="画像并比较")
    _add_table_args(run)
    run.add_argument("--task", required=True)
    run.add_argument("--roles-json", required=True)
    run.add_argument("--spec-json", default="{}")
    run.add_argument("--out", required=True)

    evaluate = sub.add_parser("evaluate", help="评价矩阵")
    evaluate.add_argument("--json", required=True, dest="json_path")
    evaluate.add_argument("--out", required=True)

    optimize = sub.add_parser("optimize", help="结构化规划")
    optimize.add_argument("--json", required=True, dest="json_path")
    optimize.add_argument("--out", required=True)

    serve = sub.add_parser("serve", help="只在本机启动网页")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            from mmsel.web import run_server

            run_server(args.host, args.port)
            return 0
        if args.command == "profile":
            frame, meta = _load(args)
            result = profile_only(frame, _json(args.roles_json), meta)
            _write_profile(Path(args.out), result["profile"])
            return 0
        if args.command == "run":
            frame, meta = _load(args)
            spec = json.loads(args.spec_json)
            spec["features_confirmed"] = True
            result = analyze(frame, _json(args.roles_json), args.task, spec, meta)
            _write_bundle(Path(args.out), result)
            return 0
        if args.command == "evaluate":
            payload = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
            result = analyze_evaluation(payload)
            _write_bundle(Path(args.out), result)
            return 0
        if args.command == "optimize":
            payload = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
            result = analyze_optimization(payload)
            _write_bundle(Path(args.out), result)
            return 0
    except UserFacingError as exc:
        print(exc.message)
        return 2
    return 1


def _add_table_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--csv", dest="csv_path")
    parser.add_argument("--xlsx", dest="xlsx_path")
    parser.add_argument("--encoding", default=None)
    parser.add_argument("--sheet", default=None)


def _load(args):
    if args.csv_path:
        frame = load_table_path(args.csv_path, encoding=args.encoding)
        return frame, {"file_id": "file1", "given_name": Path(args.csv_path).name, "format": "csv", "encoding": args.encoding, "sheets": []}
    if args.xlsx_path:
        frame = load_table_path(args.xlsx_path, sheet_name=args.sheet)
        return frame, {"file_id": "file1", "given_name": Path(args.xlsx_path).name, "format": "xlsx", "sheet": args.sheet, "sheets": [args.sheet]}
    raise UserFacingError("请提供 --csv 或 --xlsx。")


def _json(text: str) -> dict:
    if text.endswith(".json"):
        return json.loads(Path(text).read_text(encoding="utf-8"))
    return json.loads(text)


def _write_profile(path: Path, profile: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    (path / "profile.md").write_text(profile_markdown(profile), encoding="utf-8")
    (path / "profile.html").write_text(profile_html(profile), encoding="utf-8")
    print(f"已写出画像到 {path}")


def _write_bundle(path: Path, result: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if result.get("profile"):
        _write_profile(path, result["profile"])
    (path / "selection-record.json").write_text(json.dumps(result["record"], ensure_ascii=False, indent=2), encoding="utf-8")
    (path / "input-contract.json").write_text(json.dumps(result["contract"], ensure_ascii=False, indent=2), encoding="utf-8")
    (path / "report.md").write_text(report_markdown(result), encoding="utf-8")
    (path / "report.html").write_text(report_html(result), encoding="utf-8")
    print(result["explanation"])
    print(f"已写出到 {path}")


if __name__ == "__main__":
    raise SystemExit(main())
