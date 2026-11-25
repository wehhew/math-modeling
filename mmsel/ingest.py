"""读入 CSV / XLSX。不执行公式、宏、pickle，也不自动合并工作表。"""

from __future__ import annotations

import os
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from mmsel.errors import UserFacingError
from mmsel.limits import (
    MAX_COLS,
    MAX_FILE_BYTES,
    MAX_ROWS,
    MAX_XLSX_COMPRESSION_RATIO,
    MAX_XLSX_UNCOMPRESSED,
    MAX_XLSX_ZIP_FILES,
    PREVIEW_ROWS,
)

ALLOWED_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030")
REJECTED_SUFFIXES = {".pkl", ".pickle", ".xlsm", ".xlsb", ".xls", ".xlsxm"}


def _check_size(num_bytes: int, max_bytes: int) -> None:
    if num_bytes > max_bytes:
        raise UserFacingError(
            f"文件超过上限 {max_bytes} 字节（当前约 {num_bytes} 字节）。请缩小表格后再在本机分析。"
        )


def safe_upload_name(name: str) -> str:
    cleaned = str(name or "table").replace("\\", "/").split("/")[-1].strip()
    if cleaned in {"", ".", ".."}:
        raise UserFacingError("文件名无效。")
    if any(ord(char) < 32 for char in cleaned):
        raise UserFacingError("文件名含有控制字符，已拒绝。")
    return cleaned[:180]


def guard_xlsx_archive(payload: bytes) -> None:
    """在 openpyxl 解压之前拒绝压缩膨胀和包内路径穿越。"""
    if not payload.startswith(b"PK"):
        raise UserFacingError("xlsx 不是有效的压缩包。")
    try:
        archive = zipfile.ZipFile(BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise UserFacingError("xlsx 压缩包无法读取，已拒绝。") from exc
    total = 0
    count = 0
    for info in archive.infolist():
        count += 1
        if count > MAX_XLSX_ZIP_FILES:
            raise UserFacingError("xlsx 内部文件过多，已拒绝。")
        parts = info.filename.replace("\\", "/").split("/")
        if info.filename.startswith("/") or any(part == ".." for part in parts):
            raise UserFacingError("xlsx 内部路径不安全，已拒绝。")
        total += int(info.file_size)
        if total > MAX_XLSX_UNCOMPRESSED:
            raise UserFacingError(
                f"xlsx 解压后超过 {MAX_XLSX_UNCOMPRESSED} 字节，已拒绝，避免压缩膨胀占满内存。"
            )
        if info.compress_size > 0 and info.file_size > 1_000_000:
            ratio = info.file_size / info.compress_size
            if ratio > MAX_XLSX_COMPRESSION_RATIO:
                raise UserFacingError("xlsx 压缩比异常，已按压缩膨胀拒绝。")
    archive.close()


def _reject_suffix(name: str) -> None:
    suffix = Path(name).suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        raise UserFacingError("不接收 pickle 文件，也不会反序列化上传内容。")
    if suffix in {".xlsm", ".xlsb", ".xls"}:
        raise UserFacingError("不打开可能含宏的工作簿（xlsm/xls/xlsb）。请另存为不含宏、不含公式的 xlsx。")
    if suffix not in {".csv", ".xlsx", ".txt"}:
        raise UserFacingError("只接受 CSV（csv/txt）或无宏 xlsx。")


def _finalize_frame(df: pd.DataFrame, max_rows: int, max_cols: int) -> pd.DataFrame:
    if df is None or df.shape[1] == 0:
        raise UserFacingError("空表：没有列。")
    columns = []
    for col in df.columns:
        name = "" if col is None else str(col).replace("\ufeff", "").strip()
        columns.append(name)
    if any(name == "" for name in columns):
        raise UserFacingError("表头有空列名。请补上列名后再分析，工具不会猜测字段含义。")
    if len(set(columns)) != len(columns):
        raise UserFacingError("表头列名重复。请先整理列名，工具不会把重名列合并。")
    df = df.copy()
    df.columns = columns
    if len(df) == 0:
        raise UserFacingError("空表：只有表头、没有数据行。")
    if len(df) > max_rows:
        raise UserFacingError(f"行数超过上限 {max_rows}。请先缩小样本，工具不会静默抽样后假装是全量。")
    if df.shape[1] > max_cols:
        raise UserFacingError(f"列数超过上限 {max_cols}。")
    return df


def read_csv_bytes(payload: bytes, encoding: str, max_rows: int = MAX_ROWS, max_cols: int = MAX_COLS, max_bytes: int = MAX_FILE_BYTES) -> pd.DataFrame:
    if encoding not in ALLOWED_ENCODINGS:
        raise UserFacingError("编码必须显式选择 utf-8、utf-8-sig 或 gb18030。")
    _check_size(len(payload), max_bytes)
    if payload.startswith(b"\x80\x04") or payload.startswith(b"\x80\x02") or b"pickle" in payload[:80].lower():
        raise UserFacingError("内容像是 pickle，已拒绝，不会执行。")
    try:
        frame = pd.read_csv(BytesIO(payload), encoding=encoding, dtype=None, low_memory=False)
    except UnicodeError as exc:
        raise UserFacingError(
            "无法用所选编码解码。UTF-8 请选 utf-8；带 BOM 请选 utf-8-sig；国标中文请显式选 gb18030。"
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise UserFacingError("空表：文件里没有可读取的表格。") from exc
    except Exception as exc:
        from mmsel.errors import public_fail_text

        raise UserFacingError(public_fail_text(exc)) from exc
    return _finalize_frame(frame, max_rows, max_cols)


def read_csv_path(path: str | os.PathLike, encoding: str, **kwargs) -> pd.DataFrame:
    file_path = Path(path)
    _reject_suffix(file_path.name if file_path.suffix else "table.csv")
    payload = file_path.read_bytes()
    return read_csv_bytes(payload, encoding, **kwargs)


def _cell_is_formula(cell) -> bool:
    if cell.data_type == "f":
        return True
    value = cell.value
    return isinstance(value, str) and value.startswith("=")


def inspect_xlsx_bytes(payload: bytes, max_rows: int = MAX_ROWS, max_cols: int = MAX_COLS, max_bytes: int = MAX_FILE_BYTES, preview_rows: int = PREVIEW_ROWS) -> dict:
    """检查工作簿并给出各表预览。不选择表、不合并、不计算公式。"""
    _check_size(len(payload), max_bytes)
    guard_xlsx_archive(payload)
    try:
        workbook = load_workbook(BytesIO(payload), read_only=False, data_only=False, keep_vba=False)
    except Exception as exc:
        raise UserFacingError("无法读取 xlsx。请确认它不是加密包、宏工作簿或损坏文件。") from exc
    try:
        if getattr(workbook, "vba_archive", None) is not None:
            raise UserFacingError("工作簿含宏，已拒绝，不会执行宏。")
        sheets = []
        for name in workbook.sheetnames:
            worksheet = workbook[name]
            preview = []
            n_rows = 0
            n_cols = 0
            header = None
            for row_index, row in enumerate(worksheet.iter_rows()):
                if any(_cell_is_formula(cell) for cell in row):
                    raise UserFacingError(
                        f"工作表「{name}」含公式。本工具不执行公式，也不采用公式缓存值，已拒绝整个工作簿。"
                    )
                values = [cell.value for cell in row]
                if row_index == 0:
                    header = [("" if v is None else str(v).strip()) for v in values]
                    n_cols = len(header)
                    if n_cols > max_cols:
                        raise UserFacingError(f"工作表「{name}」列数超过上限 {max_cols}。")
                    continue
                if all(v is None or str(v).strip() == "" for v in values):
                    continue
                n_rows += 1
                if n_rows > max_rows:
                    raise UserFacingError(f"工作表「{name}」行数超过上限 {max_rows}。")
                if len(preview) < preview_rows:
                    preview.append(values)
            sheets.append(
                {
                    "sheet_name": name,
                    "n_rows": n_rows,
                    "n_columns": n_cols,
                    "header": header or [],
                    "preview": _preview_records(header or [], preview),
                }
            )
        if not sheets:
            raise UserFacingError("工作簿没有任何工作表。")
        return {
            "format": "xlsx",
            "sheets": sheets,
            "joined": False,
            "note": "多表只预览，不会自动拼接。若要连接，必须指定键并确认唯一性与行数膨胀。",
        }
    finally:
        workbook.close()


def load_xlsx_sheet_bytes(payload: bytes, sheet_name: str, max_rows: int = MAX_ROWS, max_cols: int = MAX_COLS, max_bytes: int = MAX_FILE_BYTES) -> pd.DataFrame:
    _check_size(len(payload), max_bytes)
    guard_xlsx_archive(payload)
    try:
        workbook = load_workbook(BytesIO(payload), read_only=False, data_only=False, keep_vba=False)
    except Exception as exc:
        raise UserFacingError("无法读取 xlsx。") from exc
    try:
        if getattr(workbook, "vba_archive", None) is not None:
            raise UserFacingError("工作簿含宏，已拒绝。")
        if sheet_name not in workbook.sheetnames:
            raise UserFacingError("所选工作表不存在。请从预览列表里选择，工具不会默认取第一张以外的表做合并。")
        rows = []
        for name in workbook.sheetnames:
            worksheet = workbook[name]
            for row in worksheet.iter_rows():
                if any(_cell_is_formula(cell) for cell in row):
                    raise UserFacingError(
                        f"工作表「{name}」含公式。本工具不执行公式，已拒绝整个工作簿。"
                    )
        worksheet = workbook[sheet_name]
        for row in worksheet.iter_rows(values_only=True):
            rows.append(list(row))
    finally:
        workbook.close()
    if not rows:
        raise UserFacingError("空表。")
    header = rows[0]
    data = rows[1:]
    frame = pd.DataFrame(data, columns=header)
    frame = frame.dropna(how="all")
    return _finalize_frame(frame, max_rows, max_cols)


def load_table_path(path: str | os.PathLike, encoding: str | None = None, sheet_name: str | None = None, **kwargs) -> pd.DataFrame:
    file_path = Path(path)
    _reject_suffix(file_path.name)
    payload = file_path.read_bytes()
    suffix = file_path.suffix.lower()
    if suffix == ".xlsx":
        if not sheet_name:
            raise UserFacingError("xlsx 必须显式选择工作表，不会默认合并多表。")
        return load_xlsx_sheet_bytes(payload, sheet_name, **kwargs)
    if encoding is None:
        raise UserFacingError("CSV 必须显式选择编码。")
    return read_csv_bytes(payload, encoding, **kwargs)


def _preview_records(header: list[str], rows: list[list]) -> list[dict]:
    records = []
    for row in rows:
        item = {}
        for idx, name in enumerate(header):
            key = name or f"列{idx+1}"
            value = row[idx] if idx < len(row) else None
            item[key] = None if value is None else str(value)
        records.append(item)
    return records


def join_frames(left: pd.DataFrame, right: pd.DataFrame, keys: list[str], how: str = "inner", confirm_join: bool = False, confirm_inflation: bool = False) -> tuple[pd.DataFrame, dict]:
    if how not in {"inner", "left"}:
        raise UserFacingError("只允许 inner 或 left 连接。")
    if not keys:
        raise UserFacingError("连接必须给出键列。")
    for key in keys:
        if key not in left.columns or key not in right.columns:
            raise UserFacingError(f"键列「{key}」在两张表中必须都存在。")
    dup_left = int(left.duplicated(keys).sum())
    dup_right = int(right.duplicated(keys).sum())
    unique_left = dup_left == 0
    unique_right = dup_right == 0
    report = {
        "keys": list(keys),
        "how": how,
        "n_left": int(len(left)),
        "n_right": int(len(right)),
        "duplicate_keys_left": dup_left,
        "duplicate_keys_right": dup_right,
        "left_key_unique": unique_left,
        "right_key_unique": unique_right,
        "joined": False,
    }
    if not confirm_join:
        report["message"] = "尚未确认连接，已拒绝合并。请先看键是否唯一，再决定是否继续。"
        raise UserFacingError(report["message"])
    merged = left.merge(right, on=keys, how=how, suffixes=("_左", "_右"))
    inflation = float(len(merged) / max(len(left), 1))
    report.update(
        {
            "n_merged": int(len(merged)),
            "inflation_vs_left": inflation,
            "joined": True,
        }
    )
    risky = (not unique_left) or (not unique_right) or inflation > 1.001 or len(merged) > max(len(left), len(right))
    report["inflation_risk"] = bool(risky)
    if risky and not confirm_inflation:
        report["joined"] = False
        report["message"] = (
            f"键不唯一或连接后行数膨胀（左 {len(left)} 行，连接后 {len(merged)} 行）。"
            "未获得膨胀确认，已拒绝把结果当作分析表。"
        )
        raise UserFacingError(report["message"])
    if len(merged) == 0:
        raise UserFacingError("连接结果为空。")
    return merged, report
