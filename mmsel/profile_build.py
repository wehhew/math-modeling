"""真实表格画像。相关不是因果；离群只标记；敏感原值默认不进摘要。"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

from mmsel.evidence import insufficient, json_safe, known, not_applicable, unknown
from mmsel.limits import PROFILE_SAMPLE_AT, PROFILE_SAMPLE_ROWS
from mmsel.roles import STRONG_SENSITIVE, suggest_column

FORMULA_PREFIXES = ("=", "+", "-", "@")


def _storage_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "text"


def _is_sensitive(name: str, role: str) -> bool:
    return role in {"sensitive", "identifier"} or bool(STRONG_SENSITIVE.search(str(name)))


def _numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.Series(np.nan, index=series.index)


def build_profile(
    frame: pd.DataFrame,
    *,
    file_id: str = "file1",
    given_name: str = "table",
    roles: dict[str, str] | None = None,
    units: dict[str, str] | None = None,
    sheet_name: str | None = None,
    other_sheets: list[dict] | None = None,
    join_report: dict | None = None,
    granularity: str | None = None,
    sample_seed: int = 20261125,
    contract_ref: str | None = None,
) -> dict:
    roles = {str(k): v for k, v in (roles or {}).items()}
    units = units or {}
    n_rows = int(len(frame))
    n_cols = int(frame.shape[1])
    use_sample = n_rows > PROFILE_SAMPLE_AT
    if use_sample:
        sample = frame.sample(n=min(PROFILE_SAMPLE_ROWS, n_rows), random_state=sample_seed)
        sample_scope = "sample"
    else:
        sample = frame
        sample_scope = "full"
    memory = int(frame.memory_usage(deep=True).sum())
    columns = []
    missing_rates = {}
    constant_items = []
    skew_items = {}
    zero_items = {}
    outlier_items = {}
    formula_like = []
    sensitive_fields = []
    for name in frame.columns:
        role = roles.get(str(name), "unassigned")
        series = frame[name]
        sensitive = _is_sensitive(str(name), role)
        if sensitive:
            sensitive_fields.append(
                {
                    "column_name": str(name),
                    "source_file_id": file_id,
                    "reason": "用户标为敏感/标识符，或列名像直接标识符。摘要不列原值。",
                    "show_raw_in_user_summary": False,
                }
            )
        storage = _storage_type(series)
        nunique = int(series.nunique(dropna=True))
        missing = float(series.isna().mean()) if n_rows else 1.0
        missing_rates[str(name)] = round(missing, 6)
        semantic, is_id, numeric_ev = _semantic(str(name), role, series, storage, nunique, n_rows)
        high = known(
            {"n_unique": nunique, "ratio": round(nunique / n_rows, 6) if n_rows else None},
            "full",
            "全量非缺失唯一值个数与占比。高基数阈值：唯一值不少于 40 且占比超过 0.5。",
            "nunique",
            n_rows,
            limitations="高基数只描述取值个数，不说明业务含义。",
        )
        if storage == "text":
            as_text = series.dropna().astype(str)
            if len(as_text) and as_text.map(lambda v: v.startswith(FORMULA_PREFIXES)).any():
                formula_like.append(str(name))
        unit_ev = (
            known(units[str(name)], "full", "单位来自用户填写。", "user", n_rows)
            if str(name) in units and units[str(name)]
            else unknown("用户未提供单位，工具不臆造单位。")
        )
        grain = (
            known(granularity, "full", "行粒度来自用户说明。", "user", n_rows)
            if granularity
            else unknown("用户未说明一行代表什么，工具不猜测样本粒度。")
        )
        note_parts = []
        hint = suggest_column(str(name), series)
        if hint and role == "unassigned":
            note_parts.append(f"建议角色：{hint}。这只是建议，未经确认不会当成该角色使用。")
        if str(name) in formula_like:
            note_parts.append("发现以等号等开头的文本。它们被当作文本保留，没有执行。")
        columns.append(
            {
                "column_name": str(name),
                "source_file_id": file_id,
                "sheet": sheet_name,
                "unit": unit_ev,
                "row_granularity": grain,
                "inferred_storage_type": known(
                    storage,
                    "full",
                    "按读入后的存储类型判断，不是业务语义。",
                    "pandas_dtype",
                    n_rows,
                ),
                "semantic_type": semantic,
                "is_identifier_code": is_id,
                "high_cardinality": high,
                "treat_as_numeric_measure": numeric_ev,
                "sensitive": sensitive,
                "unknown_semantics": role == "unassigned",
                "notes": " ".join(note_parts),
            }
        )
        non_null = series.dropna()
        if nunique <= 1 and len(non_null) > 0:
            shown = None if sensitive else json_safe(non_null.iloc[0])
            constant_items.append({"column": str(name), "n_unique": nunique, "value_if_not_sensitive": shown})
        allow_values = role in {"feature", "target"} and not sensitive
        numeric = _numeric_series(series) if allow_values else pd.Series(dtype=float)
        if allow_values and numeric.notna().sum() >= 1:
            zero_items[str(name)] = round(float((numeric.fillna(np.nan) == 0).sum() / max(numeric.notna().sum(), 1)), 6)
            usable = numeric.dropna()
            base = sample[name] if use_sample else series
            base_num = _numeric_series(base).dropna()
            scope = sample_scope
            if len(base_num) >= 8:
                skew_items[str(name)] = {
                    "skew": round(float(stats.skew(base_num.to_numpy(), bias=False)), 6),
                    "q": {k: round(float(base_num.quantile(k)), 6) for k in (0.05, 0.25, 0.5, 0.75, 0.95)},
                }
                q1 = float(base_num.quantile(0.25))
                q3 = float(base_num.quantile(0.75))
                iqr = q3 - q1
                if iqr == 0:
                    outlier_items[str(name)] = {"n_flagged": 0, "rule": "IQR为0，未标离群", "scope": scope}
                else:
                    low = q1 - 1.5 * iqr
                    high_b = q3 + 1.5 * iqr
                    flagged = int(((base_num < low) | (base_num > high_b)).sum())
                    outlier_items[str(name)] = {
                        "n_flagged": flagged,
                        "low": low,
                        "high": high_b,
                        "scope": scope,
                        "deleted": False,
                    }
            else:
                skew_items[str(name)] = {"status": "insufficient_sample", "n": int(len(base_num))}

    corr_ev, n_pairs, nonlinear_ev = _associations(frame, sample, roles, sample_scope, n_rows)
    temporal = _temporal(frame, roles, n_rows)
    grouping = _grouping(frame, roles, n_rows)
    labels = _labels(frame, roles, n_rows)
    sheets = [
        {
            "file_id": file_id,
            "sheet_name": sheet_name or given_name,
            "role_if_known": "data",
        }
    ]
    for extra in other_sheets or []:
        sheets.append(
            {
                "file_id": file_id,
                "sheet_name": extra.get("sheet_name", "unknown"),
                "role_if_known": extra.get("role_if_known", "unknown"),
                "header_issues": extra.get("header_issues", "未选中，未并入分析表。"),
            }
        )
    if join_report and join_report.get("joined"):
        join_keys = [
            {
                "join_id": "user_join",
                "left": "left",
                "right": "right",
                "key_columns": list(join_report.get("keys") or []),
                "match_rate": known(
                    {
                        "n_left": join_report.get("n_left"),
                        "n_right": join_report.get("n_right"),
                        "n_merged": join_report.get("n_merged"),
                    },
                    "full",
                    "连接行数由用户确认后的 merge 得到。",
                    "pandas.merge",
                    int(join_report.get("n_merged") or 0),
                ),
                "notes": "已确认连接与膨胀。" if join_report.get("inflation_risk") else "已确认连接。",
            }
        ]
        inflation = known(
            {
                "n_before_left": join_report.get("n_left"),
                "n_after": join_report.get("n_merged"),
                "inflation_vs_left": join_report.get("inflation_vs_left"),
                "duplicate_keys_left": join_report.get("duplicate_keys_left"),
                "duplicate_keys_right": join_report.get("duplicate_keys_right"),
            },
            "full",
            "比较连接前后行数。膨胀后的行不能默认当成独立样本。",
            "row_count_ratio",
            int(join_report.get("n_merged") or 0),
        )
    else:
        join_keys = []
        inflation = not_applicable("本次没有连接。未自动拼接多表。")
    id_cols = [name for name, role in roles.items() if role == "identifier" and name in frame.columns]
    if id_cols:
        dup = int(frame.duplicated(id_cols).sum())
        pk = known(
            {"columns": id_cols, "duplicate_rows": dup, "unique": dup == 0},
            "full",
            "按用户指定的标识符列检查重复。",
            "duplicated",
            n_rows,
            limitations="未指定标识符时不会把某一列自动当成主键。",
        )
    else:
        pk = unknown("用户没有指定标识符列，不能声称存在主键或主键唯一。")
    dup_rows = int(frame.duplicated().sum())
    profile = {
        "schema_version": 1,
        "profile_id": f"profile-{file_id}",
        "input_contract_ref": contract_ref,
        "status": "complete_with_unknowns",
        "created_on": date.today().isoformat(),
        "scope_policy": {
            "full_set_allowed_operations": ["行数", "列数", "缺失计数", "重复行", "唯一值个数", "存储类型"],
            "train_only_operations": ["填补", "缩放", "类别编码", "按目标筛选特征", "主成分拟合"],
            "split_precedes_target_driven_selection": True,
            "notes": "本画像不做按目标的特征筛选。",
        },
        "safety": {
            "macros_not_executed": True,
            "packages_not_auto_installed": True,
            "data_values_not_treated_as_instructions": True,
            "unknown_semantics_not_invented": True,
            "sensitive_fields": sensitive_fields,
        },
        "inventory": {
            "files": [
                {
                    "file_id": file_id,
                    "given_name": given_name,
                    "n_sheets": known(1 + len(other_sheets or []), "full", "已打开的工作表数量。", "workbook", n_rows),
                    "n_rows_if_known": known(n_rows, "full", "当前分析表的数据行数，不含表头。", "len", n_rows),
                    "n_columns_if_known": known(n_cols, "full", "当前分析表的列数。", "shape", n_rows),
                    "notes": "公式与宏不会执行。",
                }
            ],
            "sheets": sheets,
            "join_keys": join_keys,
            "primary_key_uniqueness": pk,
            "join_inflation": inflation,
        },
        "columns": columns,
        "quality": {
            "missing_patterns": {
                "rates": known(missing_rates, "full", "每列缺失数除以行数，全量计算。", "isna.mean", n_rows),
                "pattern_description": known(
                    "只报告各列缺失率，不把同时缺失说成某种机制。",
                    "full",
                    "没有用缺失指示做机制检验。",
                    "descriptive_only",
                    n_rows,
                    limitations="不能凭缺失图案宣称 MCAR、MAR 或 MNAR。",
                ),
                "mechanism_assertion": {
                    "allowed": False,
                    "status": "not_asserted_from_missingness_alone",
                    "notes": "缺失机制未作断言。",
                },
            },
            "duplicates": known(
                {"full_row_duplicates": dup_rows},
                "full",
                "完全相同的行数。若是合法重复测量，不能直接删除。",
                "duplicated",
                n_rows,
            ),
            "constants": known(
                constant_items,
                "full",
                "非缺失取值不超过 1 个的列。敏感列不写出常数值。",
                "nunique",
                n_rows,
            ),
            "outliers": {
                "flags": known(
                    outlier_items,
                    sample_scope,
                    "对已确认的数值特征/目标，用 1.5 倍 IQR 标记离群个数，不删除行。",
                    "iqr_1.5",
                    int(len(sample)),
                    n_rows if use_sample else None,
                    limitations="未确认语义的列和敏感列不输出分位边界。IQR 不是业务异常的证明。",
                )
                if outlier_items
                else insufficient("没有足够的已确认数值列可做离群标记。", n_rows),
                "policy": "mark_not_delete",
                "notes": "离群只标记，不删除。",
            },
            "distribution_skew": known(
                skew_items,
                sample_scope,
                "偏度与分位数只对已确认的数值特征或目标计算。",
                "scipy.stats.skew",
                int(len(sample)),
                n_rows if use_sample else None,
                limitations="样本不足的列记在各自 status 中。偏度不是季节或机制结论。",
            )
            if skew_items
            else insufficient("没有足够样本或没有已确认数值列，不算偏度。", n_rows),
            "zero_inflation": known(
                zero_items,
                "full",
                "已确认数值列中精确 0 的比例。0 的业务来源未知。",
                "count_zero",
                n_rows,
                limitations="不判断这些 0 是未发生、未记录还是真实零。",
            )
            if zero_items
            else not_applicable("没有已确认的数值列可统计精确零。"),
        },
        "relationships": {
            "linear_associations": corr_ev,
            "nonlinear_associations": nonlinear_ev,
            "correlation_is_not_causation": True,
            "multiple_comparison_risk": {
                "acknowledged": True,
                "n_pairs_screened": n_pairs,
                "notes": "两两相关会放大偶然高相关。这里不把最大相关写成发现或因果。",
            },
        },
        "temporal": temporal,
        "grouping_and_leakage": grouping,
        "labels": labels,
        "stability": {
            "data_drift": unknown("未做训练/测试或批次间的分布漂移检验，既不否认也不声称存在漂移。")
            if "time" not in roles.values()
            else insufficient("指定了时间列，但没有做漂移检验，不能声称结构已变化或保持稳定。", n_rows),
            "small_sample_instability": known(
                {"n_rows": n_rows, "elevated": n_rows < 80},
                "full",
                "行数低于 80 时提示单次划分容易被个别点影响。这是经验提示，不是检验。",
                "row_threshold",
                n_rows,
                limitations="阈值 80 只用于提示，不是定律。",
            ),
        },
        "scale_and_sampling": {
            "n_rows": known(n_rows, "full", "分析表行数。", "len", n_rows),
            "n_columns": known(n_cols, "full", "分析表列数。", "shape", n_rows),
            "memory_estimate": known(
                {"bytes": memory},
                "full",
                "pandas 深内存估计，只针对当前分析表。",
                "memory_usage",
                n_rows,
            ),
            "sampling_strategy": known(
                {
                    "counts_scope": "full",
                    "distribution_scope": sample_scope,
                    "sample_rows": int(len(sample)),
                    "seed": sample_seed if use_sample else None,
                },
                sample_scope if use_sample else "full",
                "行数、缺失、重复用全量。超过阈值时，分位数、偏度、相关和离群标记用固定种子抽样，并在条目 scope 中标明。",
                "random_sample" if use_sample else "no_sampling",
                int(len(sample)),
                n_rows if use_sample else None,
                limitations="抽样分布不能写成全量精确分位数。",
            ),
        },
        "notes": _notes(formula_like, use_sample),
    }
    return json_safe(profile)


def _semantic(name, role, series, storage, nunique, n_rows):
    if role == "identifier":
        return "identifier_code", True, known(False, "full", "用户标为标识符，不作为数值测度。", "user_role", n_rows)
    if role == "sensitive":
        return "identifier_code", True, known(False, "full", "敏感列不作为数值测度。", "user_role", n_rows)
    if role == "time":
        return "datetime", False, known(False, "full", "时间列不默认当成连续预测特征。", "user_role", n_rows)
    if role == "target" and storage in {"integer", "float"}:
        return "numeric_measure", False, known(True, "full", "用户指定的数值目标。", "user_role", n_rows)
    if role == "target":
        return "category", False, known(False, "full", "用户指定的非数值目标，按类别处理。", "user_role", n_rows)
    if role == "feature" and storage in {"integer", "float", "boolean"}:
        return "numeric_measure", False, known(True, "full", "用户确认为特征，存储类型为数值。", "user_role", n_rows)
    if role == "feature":
        return "category", False, known(False, "full", "用户确认为特征，按类别编码，不把文本编号当连续值。", "user_role", n_rows)
    if role == "group":
        return "category", False, known(False, "full", "分组列用于切分，不作为连续特征。", "user_role", n_rows)
    if role == "ignore":
        return "unknown", False, not_applicable("用户要求忽略该列。")
    return "unknown", False, unknown("字段角色未确认，不判断它能否作为数值测度。编号即使是整数也不会自动当连续特征。")


def _associations(frame, sample, roles, sample_scope, n_rows):
    cols = [c for c in frame.columns if roles.get(str(c)) in {"feature", "target"} and pd.api.types.is_numeric_dtype(frame[c])]
    cols = [c for c in cols if not _is_sensitive(str(c), roles.get(str(c), ""))]
    if len(cols) < 2 or len(sample) < 8:
        return (
            insufficient("已确认数值列不足，或样本少于 8 行，不算相关。", int(len(sample)), sample_scope),
            0,
            insufficient("样本或数值列不足，不判断非线性关系。", int(len(sample)), sample_scope),
        )
    data = sample[cols].apply(pd.to_numeric, errors="coerce")
    pearson = data.corr(method="pearson")
    spearman = data.corr(method="spearman")
    pairs = []
    gaps = []
    n_pairs = 0
    for i, left in enumerate(cols):
        for right in cols[i + 1 :]:
            n_pairs += 1
            r = pearson.loc[left, right]
            rho = spearman.loc[left, right]
            if pd.isna(r):
                continue
            pairs.append({"a": str(left), "b": str(right), "pearson": round(float(r), 4)})
            if pd.notna(rho) and abs(float(rho) - float(r)) >= 0.3:
                gaps.append({"a": str(left), "b": str(right), "pearson": round(float(r), 4), "spearman": round(float(rho), 4)})
    corr_ev = known(
        pairs,
        sample_scope,
        "仅在用户确认为特征或目标的数值列上计算皮尔逊相关。相关不是因果。",
        "pandas.corr.pearson",
        int(len(sample)),
        n_rows if sample_scope == "sample" else None,
        limitations="缺失采用成对删除。不报告 p 值，避免把多重比较里的最小 p 当发现。",
    )
    if len(sample) < 20:
        nonlinear = insufficient("行数少于 20，不比较皮尔逊与斯皮尔曼来提示非线性。", int(len(sample)), sample_scope)
    else:
        nonlinear = known(
            gaps,
            sample_scope,
            "若斯皮尔曼与皮尔逊相差至少 0.3，只记为非线性的线索，不命名具体机制。",
            "pearson_vs_spearman",
            int(len(sample)),
            n_rows if sample_scope == "sample" else None,
            limitations="这不是因果，也不是模型比较结果。",
        )
    return corr_ev, n_pairs, nonlinear


def _temporal(frame, roles, n_rows):
    time_cols = [name for name, role in roles.items() if role == "time" and name in frame.columns]
    if not time_cols:
        blank = unknown("用户未指定时间列。不能据此声称数据没有时间结构，也不能默认可以随机切分。")
        return {
            "frequency": blank,
            "trend": unknown("没有指定时间列，不算趋势。"),
            "seasonality": unknown("没有指定时间列。不凭图形或单次高低声称真实季节。"),
            "structural_change": unknown("未做变点检验。"),
            "sample_support": known(
                {"time_column_specified": False, "n_rows": n_rows},
                "full",
                "记录是否指定了时间列以及行数。",
                "user_role",
                n_rows,
            ),
        }
    name = time_cols[0]
    parsed = pd.to_datetime(frame[name], errors="coerce")
    valid = parsed.dropna()
    if len(valid) < 3:
        return {
            "frequency": insufficient("时间值无法解析或有效点少于 3，不描述频率。", int(len(valid))),
            "trend": insufficient("有效时间点不足。", int(len(valid))),
            "seasonality": unknown("样本不足以讨论季节，工具也不凭图声称季节。"),
            "structural_change": unknown("未做变点检验。"),
            "sample_support": insufficient("有效时间点不足。", int(len(valid))),
        }
    ordered = valid.sort_values()
    deltas = ordered.diff().dropna().dt.total_seconds()
    duplicate_times = int(parsed.duplicated().sum())
    monotonic = bool(parsed.dropna().is_monotonic_increasing)
    freq = known(
        {
            "n_parsed": int(parsed.notna().sum()),
            "n_missing_time": int(parsed.isna().sum()),
            "duplicate_timestamps": duplicate_times,
            "median_delta_seconds": None if deltas.empty else float(deltas.median()),
            "stored_in_increasing_order": monotonic,
        },
        "full",
        "解析时间后统计缺失、重复时间戳和相邻间隔中位数。间隔不规则只说明观测不整齐。",
        "to_datetime",
        n_rows,
        limitations="不把间隔中位数写成业务日历频率。",
    )
    return {
        "frequency": freq,
        "trend": unknown("画像阶段不对目标做趋势检验。描述性单调也不能写成已证实趋势。"),
        "seasonality": unknown("不凭波峰、图形或用户未提供的周期声称真实季节。季节基线只有在用户另行给出周期时才会作为条件基线。"),
        "structural_change": unknown("未做变点或口径变化检验，不声称存在或没有结构变化。"),
        "sample_support": known(
            {"n_parsed": int(len(valid)), "n_rows": n_rows, "cycles_claimed": None},
            "full",
            "只报告可解析的时间点数。周期数为空，因为没有声称季节。",
            "count",
            n_rows,
        ),
    }


def _grouping(frame, roles, n_rows):
    groups = [name for name, role in roles.items() if role == "group" and name in frame.columns]
    times = [name for name, role in roles.items() if role == "time" and name in frame.columns]
    if groups:
        counts = frame[groups[0]].astype(str).value_counts()
        repeated = known(
            {
                "group_column": groups[0],
                "n_groups": int(counts.size),
                "max_rows_per_group": int(counts.max()),
                "groups_with_repeats": int((counts > 1).sum()),
            },
            "full",
            "同一分组出现多行时，按行随机切分会把同一组拆进训练和测试。",
            "value_counts",
            n_rows,
        )
    else:
        repeated = unknown("用户未指定分组列。若实际是重复测量，随机按行切分会泄漏。工具不猜测分组。")
    risks = []
    if times:
        risks.append("时间列不会默认作为数值特征，避免把时间大小或未来顺序泄漏进模型。")
    if groups:
        risks.append("存在分组时，默认不能随机按行切分。")
    if "target" in roles.values():
        risks.append("目标列不会同时作为特征。")
    leakage = known(risks or ["尚未指定时间、分组或目标，泄漏风险需在确认字段后重估。"], "full", "根据用户角色列出的结构性风险，不是对某个模型的实测。", "role_rules", n_rows)
    split_unit = "unknown"
    if times and groups:
        split_unit = "time_and_group_conflict_possible"
    elif times:
        split_unit = "time"
    elif groups:
        split_unit = "group"
    return {
        "repeated_measures": repeated,
        "split_unit": known(
            split_unit,
            "full",
            "切分单位由是否指定时间和分组决定。两者同时存在时标记为可能冲突，建模前必须选择并确认。",
            "user_role",
            n_rows,
        )
        if split_unit != "unknown"
        else unknown("没有时间或分组列，切分单位仍需用户确认后才能用随机划分。"),
        "target_time_availability": unknown("目标在决策时刻是否已知，需要用户在输入约定里说明。画像不自动写成可预测。"),
        "leakage_risks": leakage,
        "time_or_group_split_first": True,
    }


def _labels(frame, roles, n_rows):
    targets = [name for name, role in roles.items() if role == "target" and name in frame.columns]
    if not targets:
        return {
            "has_supervised_label": known(False, "full", "用户没有指定监督目标。", "user_role", n_rows),
            "label_imbalance": not_applicable("无监督目标时，不计算类别不平衡，也不用准确率。"),
        }
    target = targets[0]
    series = frame[target]
    missing = int(series.isna().sum())
    observed = series.dropna()
    if pd.api.types.is_numeric_dtype(observed) and observed.nunique() > max(12, int(len(observed) * 0.2)):
        return {
            "has_supervised_label": known(
                {"column": target, "missing": missing, "kind": "numeric"},
                "full",
                "目标列的缺失个数。缺失标签在建模时会剔除并计数，不会被填成假标签。",
                "isna",
                n_rows,
            ),
            "label_imbalance": not_applicable("数值目标不计算类别不平衡。回归排序不用分类准确率。"),
        }
    counts = observed.astype(str).value_counts()
    majority = int(counts.max()) if len(counts) else 0
    minority = int(counts.min()) if len(counts) else 0
    return {
        "has_supervised_label": known(
            {"column": target, "missing": missing, "n_classes": int(counts.size), "kind": "category"},
            "full",
            "按目标的非缺失取值计数。",
            "value_counts",
            n_rows,
        ),
        "label_imbalance": known(
            {
                "counts": {str(k): int(v) for k, v in counts.items()},
                "minority": minority,
                "majority": majority,
                "minority_ratio": None if majority == 0 else round(minority / majority, 6),
            },
            "full",
            "类别计数。少数类过少时会停止并说明，不会制造交叉验证分数。",
            "value_counts",
            int(len(observed)),
            limitations="类别不均衡时不能只看准确率。",
        ),
    }


def _notes(formula_like, use_sample) -> str:
    parts = [
        "画像可以含未知项。未知保持 unknown，不用猜测填上。",
        "相关不是因果。离群只标记不删除。",
    ]
    if formula_like:
        parts.append("这些列含公式样式文本，未执行：" + "、".join(formula_like))
    if use_sample:
        parts.append("分布类统计使用抽样，计数类统计使用全量，见各条目 scope。")
    return "".join(parts)
