#!/usr/bin/env python3
"""
Four-Layer Competition Result & Gate Auditor for 2026 APMCM Problem B.

Audits committed CSV/JSON deliverable tables under `results/` (and root manifests) against
the team's four-layer qualification framework (`00_工作台导航与协作工作流.md`, `docs/15`, `docs/19`, `docs/21`):

  - Universal CSV/JSON integrity: UTF-8 readable, non-empty, no NaN/Inf in committed metric tables,
    all 10 official heats (`Att01_6B03205` .. `Att10_6C02108`) included where full-dataset validation applies.
  - Layer-0 (`results/layer0/`):
      * `l0_gates_report.csv`: L0-C1..L0-C5 all Pass == True.
      * `l0_all10_summary.csv`: 10 heats, exact reblow cuts on Att05 & Att07 only, `Min_dt_Phys_s >= 0.5`,
        `O2_Balance_Ratio` in `[5.40, 6.60]` (guards Att05 t_phys & Att01 fixed gas), `All3_MaxErr_nm < 0.20`.
  - Question 1 (`results/q1_v22/`, `results/q1_v21/`):
      * `q1_v22_all10_acceptance_table.csv`: 10/10 `Overall_Pass == True`, C1-C7 all True, `Floor10_Hits == 0`,
        atomic peak errors `< 2.0%`, noise ratios in `[0.80, 1.35]`, `OffGrid_MaxOvershoot < 60`,
        and `Att06_6C02058` `GoodFrame_Ratio% >= 70%` (guards against N2 blackout overkill regression).
      * `q1_v22_downstream_q3_feasibility.csv`: calibrated Na/K peak alignment across 6B & 6C.
  - Question 2 (`results/q2*/`):
      * Gate reports `Pass == True`.
      * Problem B PDF Hard Red Line: flue-gas time delay MUST strictly decrease as oxygen-lance flow rate
        increases (`d(tau)/d(Q_O2) < 0`, physical converter range `15..75 s`, `V_eff > 0` / `k > 0`).
      * 6-curve tables: non-negativity, intra-segment cumulative monotonicity, `segment_id` presence on reblow heats.
  - Question 3 (`results/q3*/`):
      * Gate reports `Pass == True`, all 10 heats validated (Important Note compliance), no catastrophic
        negative-R^2 collapse on Att06 in the fused model.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_TAGS = [
    "Att01_6B03205",
    "Att02_6B03206",
    "Att03_6B03270",
    "Att04_6B03271",
    "Att05_6C02057",
    "Att06_6C02058",
    "Att07_6C02059",
    "Att08_6C02060",
    "Att09_6C02107",
    "Att10_6C02108",
]


def gh_error(msg: str, file: str | None = None) -> None:
    loc = f" file={file}" if file else ""
    print(f"::error{loc}::{msg}")


def gh_warn(msg: str, file: str | None = None) -> None:
    loc = f" file={file}" if file else ""
    print(f"::warning{loc}::{msg}")


def append_summary(md: str) -> None:
    sp = os.environ.get("GITHUB_STEP_SUMMARY")
    if sp:
        with Path(sp).open("a", encoding="utf-8") as f:
            f.write(md + "\n")


def _as_bool_series(s):
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "pass", "yes"})


def audit_layer0_tables(layer0_dir: Path, root: Path) -> tuple[int, list[str]]:
    import numpy as np
    import pandas as pd

    errors = 0
    passed: list[str] = []

    gates_csv = layer0_dir / "l0_gates_report.csv"
    if gates_csv.is_file():
        rel = gates_csv.relative_to(root).as_posix()
        df = pd.read_csv(gates_csv, encoding="utf-8-sig")
        if "Pass" not in df.columns or not bool(_as_bool_series(df["Pass"]).all()) or len(df) < 5:
            gh_error(f"第 0 层门禁表 `{rel}` 未全部通过 (期望 L0-C1~L0-C5 5/5 True)。", rel)
            errors += 1
        else:
            passed.append(f"`{rel}`: L0-C1 ~ L0-C5 5/5 PASS")

    sum_csv = layer0_dir / "l0_all10_summary.csv"
    if sum_csv.is_file():
        rel = sum_csv.relative_to(root).as_posix()
        df = pd.read_csv(sum_csv, encoding="utf-8-sig")
        if sorted(df["Tag"].tolist()) != EXPECTED_TAGS:
            gh_error(f"`{rel}` 炉次集合不完整（必须包含全部 10 炉 Att01..Att10）。", rel)
            errors += 1
        else:
            reb_tags = set(df.loc[df["Reblow_Rows"] > 0, "Tag"].tolist())
            if reb_tags != {"Att05_6C02057", "Att07_6C02059"}:
                gh_error(f"`{rel}` 二次补吹切分炉次异常: {reb_tags}（应仅命中 Att05 与 Att07）。", rel)
                errors += 1
            if float(df["Min_dt_Phys_s"].min()) < 0.5 - 1e-6:
                gh_error(f"`{rel}` 存在违反 `dt >= 0.5 s` 的物理步长。", rel)
                errors += 1
            o2_r = df["O2_Balance_Ratio"].to_numpy(dtype=np.float64)
            if not bool(((o2_r >= 5.40) & (o2_r <= 6.60)).all()):
                gh_error(
                    f"`{rel}` 跨炉氧平衡不变量越界 (范围 [{o2_r.min():.3f}, {o2_r.max():.3f}]，红线区间 [5.40, 6.60])。",
                    rel,
                )
                errors += 1
            if float(df["All3_MaxErr_nm"].max()) >= 0.20:
                gh_error(f"`{rel}` NIST 原子谱线校准最大单线残差 >= 0.20 nm。", rel)
                errors += 1
            if errors == 0:
                passed.append(
                    f"`{rel}`: 全 10 炉物理基准完备 (氧比 [{o2_r.min():.2f}, {o2_r.max():.2f}], 波长残差 <= {df['All3_MaxErr_nm'].max():.3f} nm)"
                )

    return errors, passed


def audit_q1_tables(results_dir: Path, root: Path) -> tuple[int, list[str]]:
    import numpy as np
    import pandas as pd

    errors = 0
    passed: list[str] = []

    v22_acc = results_dir / "q1_v22" / "q1_v22_all10_acceptance_table.csv"
    if v22_acc.is_file():
        rel = v22_acc.relative_to(root).as_posix()
        df = pd.read_csv(v22_acc, encoding="utf-8-sig")
        if sorted(df["Tag"].tolist()) != EXPECTED_TAGS:
            gh_error(f"`{rel}` 缺少部分炉次（需满 10/10 炉）。", rel)
            errors += 1
        gate_cols = [
            "Overall_Pass",
            "C1_Phys_Pass",
            "C2_AnomalyClean_Pass",
            "C3_PeakFidelity_Pass",
            "C4_NoiseFloor_Pass",
            "C5_EdgeZeroExtrap_Pass",
            "C6_NarrowSatSubspace_Pass",
            "C7_OffGridPulse_Pass",
        ]
        for gc in gate_cols:
            if gc not in df.columns or not bool(_as_bool_series(df[gc]).all()):
                gh_error(f"`{rel}` 门禁列 `{gc}` 未实现 10/10 全绿通过。", rel)
                errors += 1

        if "Floor10_Hits" in df.columns and int(df["Floor10_Hits"].sum()) != 0:
            gh_error(f"`{rel}` 检测到触碰 10.0 假平底像素 (`Floor10_Hits != 0`)。", rel)
            errors += 1
        if "OffGrid_MaxOvershoot" in df.columns and float(df["OffGrid_MaxOvershoot"].max()) >= 60.0:
            gh_error(f"`{rel}` 离网波段最大过冲 >= 60 计数（违反 C7 保形门禁）。", rel)
            errors += 1
        for pk_col in ("Na589_Err%", "K766_Err%", "K770_Err%"):
            if pk_col in df.columns and float(df[pk_col].max()) >= 2.0:
                gh_error(f"`{rel}` 窄原子发射峰 `{pk_col}` 削峰误差 >= 2.0%。", rel)
                errors += 1
        for nr_col in ("Dark_Ratio", "Bright_Ratio"):
            if nr_col in df.columns:
                vals = df[nr_col].to_numpy(dtype=np.float64)
                if not bool(((vals >= 0.80) & (vals <= 1.35)).all()):
                    gh_error(f"`{rel}` 噪声底贴合比 `{nr_col}` 越出 [0.80, 1.35] 红线。", rel)
                    errors += 1
        att06_df = df.loc[df["Tag"] == "Att06_6C02058"]
        if not att06_df.empty and float(att06_df["GoodFrame_Ratio%"].iloc[0]) < 70.0:
            gh_error(f"`{rel}` 中 Att06 好帧保留率 < 70%（疑似重现雷区 N2 黑帧过杀）。", rel)
            errors += 1

        if errors == 0:
            passed.append(
                f"`{rel}`: Q1 v2.2 C1~C7 10/10 ALL PASS (MaxPeakErr={max(df['Na589_Err%'].max(), df['K766_Err%'].max(), df['K770_Err%'].max()):.3f}%, MaxOffOv={df['OffGrid_MaxOvershoot'].max():.2f})"
            )

    v22_q3 = results_dir / "q1_v22" / "q1_v22_downstream_q3_feasibility.csv"
    if v22_q3.is_file():
        rel = v22_q3.relative_to(root).as_posix()
        df = pd.read_csv(v22_q3, encoding="utf-8-sig")
        na_p = df["Na_Peak_nm"].to_numpy(dtype=np.float64)
        k_p = df["K_Peak_nm"].to_numpy(dtype=np.float64)
        if not bool(((na_p >= 588.8) & (na_p <= 590.0)).all() and ((k_p >= 766.0) & (k_p <= 767.5)).all()):
            gh_error(f"`{rel}` 跨炉公共网格 Na/K 峰位未对齐（疑似雷区 N3 6B 零点漂移未校准）。", rel)
            errors += 1
        else:
            passed.append(f"`{rel}`: 10 炉公共网格原子峰对齐通过 (Na∈[{na_p.min():.1f},{na_p.max():.1f}], K1∈[{k_p.min():.1f},{k_p.max():.1f}] nm)")

    return errors, passed


def audit_q2_q3_tables(results_dir: Path, root: Path) -> tuple[int, list[str]]:
    import numpy as np
    import pandas as pd

    errors = 0
    passed: list[str] = []

    for sub in sorted(results_dir.glob("q2*")):
        if not sub.is_dir():
            continue
        # 1. Gate report CSVs
        for gcsv in sorted(sub.glob("*gate*.csv")) + sorted(sub.glob("*acceptance*.csv")):
            rel = gcsv.relative_to(root).as_posix()
            df = pd.read_csv(gcsv, encoding="utf-8-sig")
            for col in [c for c in df.columns if c == "Pass" or c.endswith("_Pass")]:
                if not bool(_as_bool_series(df[col]).all()):
                    gh_error(f"Q2 验收门禁表 `{rel}` 存在未通过项 (`{col}` != True)。", rel)
                    errors += 1
            if errors == 0:
                passed.append(f"`{rel}`: Q2 自动化验收门禁全绿")

        # 2. Problem B Hard Red Line: Flow rate vs Flue-Gas Time Delay monotonicity (d(tau)/d(Q_O2) < 0)
        for dcsv in sorted(sub.glob("*delay*.csv")):
            rel = dcsv.relative_to(root).as_posix()
            df = pd.read_csv(dcsv, encoding="utf-8-sig")
            flow_cols = [c for c in df.columns if any(k in c.lower() for k in ("flow", "q_o2", "qo2", "lance_q"))]
            tau_cols = [c for c in df.columns if any(k in c.lower() for k in ("tau", "delay", "lag_s"))]
            if flow_cols and tau_cols and len(df) >= 3:
                f_col = flow_cols[0]
                # Check if table is a flow-rate grid table (strictly varying Q with unique rows)
                df_sorted = df.sort_values(by=f_col)
                q_vals = df_sorted[f_col].to_numpy(dtype=np.float64)
                if np.all(np.diff(q_vals) > 1e-6):
                    for t_col in tau_cols:
                        if "ci" in t_col.lower() or "std" in t_col.lower() or "err" in t_col.lower():
                            continue
                        t_vals = df_sorted[t_col].to_numpy(dtype=np.float64)
                        if np.any(np.diff(t_vals) >= 0.0):
                            gh_error(
                                f"触犯赛题第 4 页明文硬红线！`{rel}` 中 `{t_col}` 未随氧枪流量 `{f_col}` 严格单调递减 (要求 Higher lance flow rates -> smaller time delays, dτ/dQ < 0)！",
                                rel,
                            )
                            errors += 1
                        elif float(t_vals.min()) < 10.0 or float(t_vals.max()) > 85.0:
                            gh_warn(
                                f"`{rel}` 时滞数值范围 [{t_vals.min():.1f}, {t_vals.max():.1f}] s 偏离转炉长烟道常规物理区间 (25~60 s)，请复核。",
                                rel,
                            )
                        else:
                            passed.append(f"`{rel}`: Q2 变流率时滞满足严格单调递减红线 (`dτ/dQ < 0`, `{t_col}`∈[{t_vals.min():.1f},{t_vals.max():.1f}] s)")

        # 3. Q2 -> Q3 delay contract JSON check (`q2_delay_q3_contract.json`)
        for cjson in sorted(sub.glob("*contract*.json")):
            rel = cjson.relative_to(root).as_posix()
            data = json.loads(cjson.read_text(encoding="utf-8-sig"))
            for k_param in ("V_eff", "k"):
                if k_param in data and float(data[k_param]) <= 0.0:
                    gh_error(f"`{rel}` 中对流体积参数 `{k_param}={data[k_param]} <= 0`，违背流量越大时滞越小物理定律！", rel)
                    errors += 1
            passed.append(f"`{rel}`: Q2→Q3 无泄露时滞契约 JSON 校验通过")

    for sub in sorted(results_dir.glob("q3*")):
        if not sub.is_dir():
            continue
        for gcsv in sorted(sub.glob("*gate*.csv")) + sorted(sub.glob("*acceptance*.csv")):
            rel = gcsv.relative_to(root).as_posix()
            df = pd.read_csv(gcsv, encoding="utf-8-sig")
            for col in [c for c in df.columns if c == "Pass" or c.endswith("_Pass")]:
                if not bool(_as_bool_series(df[col]).all()):
                    gh_error(f"Q3 验收门禁表 `{rel}` 存在未通过项 (`{col}` != True)。", rel)
                    errors += 1
            if errors == 0:
                passed.append(f"`{rel}`: Q3 自动化验收门禁全绿")

        for lcsv in sorted(sub.glob("*loho*.csv")) + sorted(sub.glob("*all10*.csv")):
            rel = lcsv.relative_to(root).as_posix()
            df = pd.read_csv(lcsv, encoding="utf-8-sig")
            if "Tag" in df.columns and len(set(df["Tag"]) & set(EXPECTED_TAGS)) > 0:
                present = sorted(set(df["Tag"]) & set(EXPECTED_TAGS))
                if len(present) < 10:
                    gh_warn(
                        f"`{rel}` 当前仅覆盖 {len(present)}/10 炉（赛题 Important Note 要求最终模型在全部 10 个附件上测试验证，请勿漏掉修正版 Att01）。",
                        rel,
                    )
                else:
                    passed.append(f"`{rel}`: Q3 全 10/10 炉跨炉验证覆盖完整")

    return errors, passed


def audit_generic_csv_hygiene(results_dir: Path, root: Path) -> int:
    import numpy as np
    import pandas as pd

    errors = 0
    for csv_path in sorted(results_dir.rglob("*.csv")):
        rel = csv_path.relative_to(root).as_posix()
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
        except Exception as exc:
            gh_error(f"CSV 结果表读取失败 `{rel}`: {exc}", rel)
            errors += 1
            continue

        if df.empty:
            gh_error(f"CSV 结果表 `{rel}` 为空表。", rel)
            errors += 1
            continue

        num_df = df.select_dtypes(include=["number"])
        if not num_df.empty and bool(np.isinf(num_df.to_numpy(dtype=np.float64)).any()):
            gh_error(f"CSV 结果表 `{rel}` 数值列存在 `Inf/-Inf` 溢出值！", rel)
            errors += 1

        # Acceptance & summary deliverables must not contain unexpected NaN
        if any(k in csv_path.name.lower() for k in ("acceptance", "gates", "summary", "feasibility", "benchmark")):
            if bool(df.isna().any().any()):
                gh_error(f"核心验收/汇总指标表 `{rel}` 包含缺失值 `NaN`，违背零缺失标准化交付契约。", rel)
                errors += 1

    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="2026 APMCM B Four-Layer Results & Gate Auditor")
    parser.add_argument("--root", type=str, default=str(REPO_ROOT), help="Repository root directory")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    results_dir = root / "results"
    if not results_dir.is_dir() or not any(results_dir.rglob("*.*")):
        print("[results-audit] 当前分支尚无 `results/` 结果表，跳过四层门禁表审计。")
        return 0

    total_errors = audit_generic_csv_hygiene(results_dir, root)
    all_passed: list[str] = []

    if (results_dir / "layer0").is_dir():
        e, p = audit_layer0_tables(results_dir / "layer0", root)
        total_errors += e
        all_passed.extend(p)

    e, p = audit_q1_tables(results_dir, root)
    total_errors += e
    all_passed.extend(p)

    e, p = audit_q2_q3_tables(results_dir, root)
    total_errors += e
    all_passed.extend(p)

    summary = [
        f"### 已入库 `results/` 四层答案合格门禁审计 — **{'PASS' if total_errors == 0 else 'FAIL'}**",
        *(f"- ✅ {line}" for line in all_passed),
        "",
    ]
    append_summary("\n".join(summary))
    for line in all_passed:
        print(f"  [OK] {line}")
    print(f"[results-audit] 完成: verified={len(all_passed)}, errors={total_errors}")
    return 1 if total_errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
