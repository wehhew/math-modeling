"""生成明确标注为合成数据的示例。不读取任何真实用户表。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demos"


def main() -> None:
    DEMOS.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261125)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 1.8 * x1 - 0.7 * np.nan_to_num(x2, nan=0.0) + rng.normal(0, 0.35, n)
    x2[::17] = np.nan
    regression = pd.DataFrame(
        {
            "编号": [f"U{i:04d}" for i in range(n)],
            "手机": [f"P1380000{i:04d}" for i in range(n)],
            "城市": rng.choice(["甲", "乙", "丙", "丁"], n),
            "x1": np.round(x1, 4),
            "x2": np.round(x2, 4),
            "常数列": 1,
            "分组": [f"G{i % 12:02d}" for i in range(n)],
            "目标": np.round(y, 4),
        }
    )
    regression.to_csv(DEMOS / "regression_mixed.csv", index=False, encoding="utf-8")
    regression.to_csv(DEMOS / "regression_utf8bom.csv", index=False, encoding="utf-8-sig")
    regression.to_csv(DEMOS / "regression_gb18030.csv", index=False, encoding="gb18030")

    n_clf = 160
    x1c = rng.normal(0, 1, n_clf)
    x2c = rng.normal(0, 1, n_clf)
    score = 1.4 * x1c - 0.8 * x2c
    label = np.where(score + rng.normal(0, 0.4, n_clf) > 0.8, "是", "否")
    pd.DataFrame(
        {
            "编号": [f"C{i:04d}" for i in range(n_clf)],
            "x1": np.round(x1c, 4),
            "x2": np.round(x2c, 4),
            "城市": rng.choice(["甲", "乙", "丙"], n_clf),
            "类别": label,
        }
    ).to_csv(DEMOS / "classification_imbalance.csv", index=False, encoding="utf-8")

    multi = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, 90),
            "x2": rng.normal(0, 1, 90),
            "类别": np.repeat(["甲", "乙", "丙"], 30),
        }
    )
    multi.to_csv(DEMOS / "classification_multiclass.csv", index=False, encoding="utf-8")

    days = pd.date_range("2024-01-01", periods=84, freq="D")
    series = [10.0]
    for i in range(1, len(days)):
        series.append(0.65 * series[-1] + 0.2 * np.sin(2 * np.pi * i / 7) + float(rng.normal(0, 0.15)))
    pd.DataFrame(
        {
            "日期": days.strftime("%Y-%m-%d"),
            "分组": [f"E{i % 6}" for i in range(len(days))],
            "目标": np.round(series, 4),
        }
    ).to_csv(DEMOS / "timeseries_daily.csv", index=False, encoding="utf-8")

    centers = np.array([[0, 0], [3.2, 0.2], [0.4, 3.1]])
    blobs = []
    for idx, center in enumerate(centers):
        blobs.append(center + rng.normal(0, 0.28, size=(40, 2)))
    xy = np.vstack(blobs)
    pd.DataFrame({"编号": [f"K{i:03d}" for i in range(len(xy))], "x": xy[:, 0], "y": xy[:, 1]}).to_csv(
        DEMOS / "cluster_blobs.csv", index=False, encoding="utf-8"
    )

    book = Workbook()
    observed = book.active
    observed.title = "观测"
    observed.append(list(regression.columns))
    for row in regression.head(30).itertuples(index=False):
        observed.append(list(row))
    dictionary = book.create_sheet("字典")
    dictionary.append(["列名", "说明"])
    dictionary.append(["编号", "合成标识，不是特征"])
    dictionary.append(["目标", "合成回归目标"])
    book.save(DEMOS / "workbook.xlsx")

    (DEMOS / "evaluation_matrix.json").write_text(
        """{
  "alternatives": ["甲", "乙", "丙"],
  "criteria": [
    {"name": "成本", "direction": "cost", "weight": 0.35},
    {"name": "收益", "direction": "benefit", "weight": 0.65}
  ],
  "matrix": [[12, 70], [30, 95], [18, 80]],
  "question": "合成评价示例，没有真实标签"
}
""",
        encoding="utf-8",
    )
    (DEMOS / "ahp_consistent.json").write_text(
        """{
  "criteria": ["成本", "收益", "风险"],
  "pairwise": [[1, 2, 4], [0.5, 1, 2], [0.25, 0.5, 1]]
}
""",
        encoding="utf-8",
    )
    (DEMOS / "ahp_inconsistent.json").write_text(
        """{
  "criteria": ["甲", "乙", "丙"],
  "pairwise": [[1, 9, 0.111111], [0.111111, 1, 9], [9, 0.111111, 1]]
}
""",
        encoding="utf-8",
    )
    (DEMOS / "lp_feasible.json").write_text(
        """{
  "sense": "maximize",
  "variables": [
    {"name": "x", "type": "continuous", "lb": 0},
    {"name": "y", "type": "continuous", "lb": 0}
  ],
  "objective": {"x": 3, "y": 5},
  "constraints": [{"name": "cap", "coefs": {"x": 1, "y": 1}, "sense": "<=", "rhs": 4}],
  "time_limit_sec": 5,
  "question": "合成线性规划"
}
""",
        encoding="utf-8",
    )
    (DEMOS / "milp_feasible.json").write_text(
        """{
  "sense": "maximize",
  "variables": [
    {"name": "x", "type": "integer", "lb": 0},
    {"name": "y", "type": "integer", "lb": 0}
  ],
  "objective": {"x": 1, "y": 1},
  "constraints": [{"name": "cap", "coefs": {"x": 1, "y": 1}, "sense": "<=", "rhs": 1.5}],
  "time_limit_sec": 5
}
""",
        encoding="utf-8",
    )
    (DEMOS / "binary_feasible.json").write_text(
        """{
  "sense": "maximize",
  "variables": [
    {"name": "x", "type": "binary"},
    {"name": "y", "type": "binary"}
  ],
  "objective": {"x": 3, "y": 4},
  "constraints": [{"name": "cap", "coefs": {"x": 2, "y": 3}, "sense": "<=", "rhs": 5}],
  "time_limit_sec": 5
}
""",
        encoding="utf-8",
    )
    (DEMOS / "lp_infeasible.json").write_text(
        """{
  "sense": "minimize",
  "variables": [{"name": "x", "type": "continuous", "lb": 0, "ub": 1}],
  "objective": {"x": 1},
  "constraints": [{"name": "too", "coefs": {"x": 1}, "sense": ">=", "rhs": 2}],
  "time_limit_sec": 5
}
""",
        encoding="utf-8",
    )
    (DEMOS / "lp_unbounded.json").write_text(
        """{
  "sense": "maximize",
  "variables": [{"name": "x", "type": "continuous", "lb": 0}],
  "objective": {"x": 1},
  "constraints": [],
  "time_limit_sec": 5
}
""",
        encoding="utf-8",
    )
    (DEMOS / "README.md").write_text(
        """# 合成示例

这些 CSV、XLSX 和 JSON 都是脚本生成的假数据，用来走通画像、比较和求解。
它们不是真实用户数据，也不能当成业务结论。

重新生成：`python tools/build_demos.py`
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
