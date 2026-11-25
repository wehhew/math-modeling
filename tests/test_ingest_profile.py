import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

from mmsel.errors import UserFacingError
from mmsel.ingest import inspect_xlsx_bytes, join_frames, load_table_path, load_xlsx_sheet_bytes, read_csv_bytes
from mmsel.profile_build import build_profile
from mmsel.records import validate
from mmsel.roles import suggest_roles

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demos"


def test_encodings_and_bom():
    utf8 = (DEMOS / "regression_mixed.csv").read_bytes()
    frame = read_csv_bytes(utf8, "utf-8")
    assert "目标" in frame.columns
    bom = (DEMOS / "regression_utf8bom.csv").read_bytes()
    assert bom.startswith(b"\xef\xbb\xbf")
    bom_frame = read_csv_bytes(bom, "utf-8-sig")
    assert bom_frame.columns[0] == "编号"
    gb = (DEMOS / "regression_gb18030.csv").read_bytes()
    with pytest.raises(UserFacingError):
        read_csv_bytes(gb, "utf-8")
    gb_frame = read_csv_bytes(gb, "gb18030")
    assert "城市" in gb_frame.columns


def test_empty_oversize_pickle_and_formula_text():
    with pytest.raises(UserFacingError):
        read_csv_bytes("编号,目标\n".encode("utf-8"), "utf-8")
    with pytest.raises(UserFacingError):
        read_csv_bytes("a,b\n1,2\n3,4\n".encode(), "utf-8", max_rows=1)
    with pytest.raises(UserFacingError):
        read_csv_bytes(b"\x80\x04\x95\x00", "utf-8")
    with pytest.raises(UserFacingError):
        read_csv_bytes(b"a", "utf-8", max_bytes=0)
    kept = read_csv_bytes("式子,值\n=1+1,3\n".encode("utf-8"), "utf-8")
    assert kept.loc[0, "式子"] == "=1+1"
    assert kept.loc[0, "值"] == 3


def test_xlsx_sheet_choice_formula_and_join():
    path = DEMOS / "workbook.xlsx"
    payload = path.read_bytes()
    info = inspect_xlsx_bytes(payload)
    assert [item["sheet_name"] for item in info["sheets"]] == ["观测", "字典"]
    assert info["joined"] is False
    with pytest.raises(UserFacingError):
        load_table_path(path)
    chosen = load_xlsx_sheet_bytes(payload, "观测")
    assert len(chosen) == 30
    book = Workbook()
    sheet = book.active
    sheet.title = "计算"
    sheet["A1"] = "值"
    sheet["A2"] = "=1+1"
    raw = BytesIO()
    book.save(raw)
    with pytest.raises(UserFacingError) as exc:
        inspect_xlsx_bytes(raw.getvalue())
    assert "公式" in exc.value.message
    assert "2" not in exc.value.message or "不执行" in exc.value.message
    left = pd.DataFrame({"键": [1, 1, 2], "金额": [5, 6, 7]})
    right = pd.DataFrame({"键": [1, 1], "品名": ["茶", "书"]})
    with pytest.raises(UserFacingError):
        join_frames(left, right, ["键"], confirm_join=False)
    with pytest.raises(UserFacingError):
        join_frames(left, right, ["键"], confirm_join=True, confirm_inflation=False)
    merged, report = join_frames(left, right, ["键"], confirm_join=True, confirm_inflation=True)
    assert report["inflation_risk"] is True
    assert len(merged) > len(left)


def test_profile_schema_masking_and_sample_scope():
    frame = pd.read_csv(DEMOS / "regression_mixed.csv")
    roles = {"编号": "identifier", "手机": "sensitive", "城市": "feature", "x1": "feature", "x2": "feature", "常数列": "ignore", "分组": "group", "目标": "target"}
    profile = build_profile(frame, roles=roles, given_name="regression_mixed.csv", file_id="file1")
    validate("profile.schema.json", profile)
    text = json.dumps(profile, ensure_ascii=False)
    assert "P13800000000" not in text
    assert profile["quality"]["missing_patterns"]["mechanism_assertion"]["allowed"] is False
    assert profile["quality"]["outliers"]["policy"] == "mark_not_delete"
    assert profile["relationships"]["correlation_is_not_causation"] is True
    assert profile["temporal"]["seasonality"]["status"] == "unknown"
    assert profile["safety"]["macros_not_executed"] is True
    suggestions = suggest_roles(frame)
    assert suggestions["编号"] == "identifier"
    assert suggestions["手机"] == "sensitive"
    big = pd.DataFrame({"x": range(2600), "y": range(2600)})
    sampled = build_profile(big, roles={"x": "feature", "y": "target"})
    assert sampled["scale_and_sampling"]["n_rows"]["scope"] == "full"
    assert sampled["quality"]["distribution_skew"]["scope"] == "sample"
    validate("profile.schema.json", sampled)
