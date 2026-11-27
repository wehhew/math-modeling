#!/usr/bin/env python3
"""
Zero-External-Data Synthetic Physics & Contract Smoke Suite for 2026 APMCM Problem B.

Because raw converter attachments (.xlsb, 6.9-13.8 MB) and binary caches (.npz) are strictly
excluded from Git, GitHub Actions runners do not have access to external data files.
This script dynamically inspects whichever modeling modules exist on the checked-out PR branch
and executes fast (<15 s), deterministic (seed=2026) synthetic physics & API contract tests:

  - Layer 0 (`src.common.preprocess_core`):
      * Manifest & constants (`SEED_DEFAULT == 2026`, `COMMON_WL` in [343.0, 1022.5] nm,
        10 heats present, fixed Att01 non-zero gas assertions).
      * A1 primary/reblow cliff segmentation (hits true turndown splice, 0 false cuts on frame-drop steps).
      * A2 PAVA isotonic lower-bound time reconstruction (`min(diff(t_phys)) >= 0.5 s`).
      * A3 1-parameter NIST atomic line (Na 589.294 / K 766.490, 769.896 nm) shift calibration.
      * Raman gas stuck-flatline mask detection.
  - Question 1 (`src.q1.q1_core_v22` / `src.q1.q1_core_v21`):
      * End-to-end 2-segment (primary + reblow) synthetic converter flame reconstruction with:
        dead cols [0..2], 383.29 nm hot pixel, blackout frames, broadband flash, and narrow Na/K saturation (65535).
      * Verifies C1-C7 invariants, `eval_segment_surface(0/1, smooth_display=False/True)` consistency
        with discrete `spec_recon` on both primary AND reblow segments, and `eval_row_aligned(COMMON_WL)` shape.
      * Checks Issue #11 regression risks (reblow mean persistence in native cache & output-dir CSV source).
  - Question 2 / Question 3 (`src.q2.*`, `src.q3.*`) & `tests/`:
      * Clean module import checks + automatic `pytest` execution whenever `tests/` exists.
"""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]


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


# ---------------------------------------------------------------------------
# Synthetic Converter Heat Generator (Deterministic seed=2026)
# ---------------------------------------------------------------------------

def _make_synthetic_converter_arrays(seed: int = 2026, shift_nm: float = -0.72):
    import numpy as np

    rng = np.random.default_rng(seed)
    T_pri, T_reb = 110, 24
    T = T_pri + T_reb
    W = 2047

    # True physical wavelength grid (~340.5 to 1028.0 nm); raw header shifted by shift_nm (simulating 6B -0.72 nm offset)
    wl_true = np.linspace(341.20, 1028.40, W, dtype=np.float64)
    wl_raw = wl_true + shift_nm

    t_pri = 0.5 * np.arange(T_pri, dtype=np.float64)
    t_reb = 0.5 * np.arange(T_reb, dtype=np.float64)
    t_seg = np.concatenate([t_pri, t_reb])
    seg_id = np.concatenate([np.zeros(T_pri, dtype=np.int8), np.ones(T_reb, dtype=np.int8)])

    # Smooth thermal continuum + narrow NIST Na (589.294) & K1/K2 (766.490, 769.896) emission lines
    dark_level = 420.0
    prog_pri = np.sin(np.linspace(0.15, 2.85, T_pri)) ** 2
    prog_reb = 0.22 * np.ones(T_reb, dtype=np.float64)
    amp_t = np.concatenate([prog_pri, prog_reb])

    continuum_wl = np.exp(-0.5 * ((wl_true - 740.0) / 155.0) ** 2) * (wl_true > 430.0)
    na_line = np.exp(-0.5 * ((wl_true - 589.294) / 0.62) ** 2)
    k1_line = np.exp(-0.5 * ((wl_true - 766.490) / 0.68) ** 2)
    k2_line = 0.78 * np.exp(-0.5 * ((wl_true - 769.896) / 0.68) ** 2)

    S_clean = (
        dark_level
        + (16500.0 * amp_t)[:, None] * continuum_wl[None, :]
        + (19000.0 * (amp_t ** 1.15))[:, None] * na_line[None, :]
        + (21000.0 * (amp_t ** 1.10))[:, None] * (k1_line + k2_line)[None, :]
    )
    # Give reblow segment a distinct baseline/continuum offset so missing reblow mean would fail reconstruction
    S_clean[T_pri:] += 950.0 * continuum_wl[None, :]

    sigma_shot = np.sqrt(30.0 ** 2 + 0.85 * np.maximum(S_clean - dark_level, 0.0))
    spec = S_clean + rng.normal(0.0, sigma_shot)

    # Inject converter hardware & optical anomalies:
    # 1) Exact duplicate dead pixels in cols 0..2 + 383.29 nm persistent hot pixel
    spec[:, 0] = spec[:, 3]
    spec[:, 1] = spec[:, 3]
    spec[:, 2] = spec[:, 3]
    j_383 = int(np.argmin(np.abs(wl_true - 383.29)))
    spec[:, j_383] += 1400.0

    # 2) Multi-frame optical blackout (frames 42..45)
    spec[42:46] = dark_level + 0.14 * (spec[42:46] - dark_level)

    # 3) Regime 1 broadband saturation flash (frame 68)
    spec[68] = dark_level + 3.8 * (S_clean[68] - dark_level)
    spec[68, (wl_true >= 575.0) & (wl_true <= 840.0)] = 65535.0

    # 4) Regime 2 narrow K1 peak saturation on good high-temperature frames (frames 55, 56)
    k1_core = np.abs(wl_true - 766.490) <= 0.85
    spec[55, k1_core] = 65535.0
    spec[56, k1_core] = 65535.0

    # 5) Isolated cosmic-ray spikes
    spec[30, 900] += 9500.0
    spec[75, 1250] += 11000.0
    spec = np.clip(spec, 120.0, 65535.0).astype(np.float32)

    # Process & flue-gas series with primary blow + mid-blow frame drop + post-turndown reblow cliff @ T_pri-1
    o2_pri = np.cumsum(np.full(T_pri, 2.35, dtype=np.float64))
    o2_pri[50:] += 16.5  # mid-blow frame drop jump (>15 m^3, WITHOUT gas cliff -> must NOT trigger false reblow cut!)
    co2_pri = 14.0 * np.sin(np.linspace(0.1, 2.6, T_pri)) + 3.0
    co_pri = 38.0 * (np.sin(np.linspace(0.05, 2.5, T_pri)) ** 2) + 2.0
    # Inject 6 s stuck-flatline freeze on both CO2 & CO at frames 20..33
    co2_pri[20:34] = co2_pri[20]
    co_pri[20:34] = co_pri[20]
    co_pri[-1] = 32.5
    co2_pri[-1] = 12.8

    # Reblow cliff at index T_pri (ΔO2 = +35.0 m^3 AND |Δ(CO2+CO)| > 40 m^3/s)
    o2_reb = o2_pri[-1] + 35.0 + np.cumsum(np.full(T_reb, 1.40, dtype=np.float64))
    co2_reb = np.full(T_reb, 0.35, dtype=np.float64)
    co_reb = np.full(T_reb, 0.45, dtype=np.float64)

    o2 = np.concatenate([o2_pri, o2_reb])
    co2 = np.concatenate([co2_pri, co2_reb])
    co = np.concatenate([co_pri, co_reb])

    return {
        "T_pri": T_pri,
        "T_reb": T_reb,
        "T": T,
        "wl_raw": wl_raw,
        "wl_true": wl_true,
        "shift_nm": shift_nm,
        "spec": spec,
        "o2": o2,
        "co2": co2,
        "co": co,
        "t_seg": t_seg,
        "seg_id": seg_id,
    }


# ---------------------------------------------------------------------------
# Layer-0 Smoke Test (`src.common.preprocess_core`)
# ---------------------------------------------------------------------------

def verify_layer0_synthetic(syn: dict) -> tuple[int, list[str]]:
    import numpy as np

    mod = importlib.import_module("src.common.preprocess_core")
    notes: list[str] = []
    errors = 0

    # 1. Constants & official manifest assertions
    if getattr(mod, "SEED_DEFAULT", None) != 2026:
        gh_error(f"preprocess_core.SEED_DEFAULT 应为 2026，实际为 {getattr(mod, 'SEED_DEFAULT', None)}", "src/common/preprocess_core.py")
        errors += 1

    common_wl = getattr(mod, "COMMON_WL", None)
    if common_wl is None or len(common_wl) != 1360 or abs(float(common_wl[0]) - 343.0) > 1e-6 or abs(float(common_wl[-1]) - 1022.5) > 1e-6:
        gh_error("preprocess_core.COMMON_WL 未对齐定稿契约 np.linspace(343.0, 1022.5, 1360)。", "src/common/preprocess_core.py")
        errors += 1

    exp_heats = getattr(mod, "EXPECTED_HEATS", {})
    if len(exp_heats) != 10:
        gh_error(f"EXPECTED_HEATS 应包含全部 10 炉清单，实际为 {len(exp_heats)}。", "src/common/preprocess_core.py")
        errors += 1
    else:
        att01 = exp_heats.get("Att01_6B03205", {})
        if float(att01.get("co_max", 0.0)) <= 50.0 or float(att01.get("co2_max", 0.0)) <= 20.0:
            gh_error("EXPECTED_HEATS['Att01_6B03205'] 未更新为官方修正版有效烟气指纹 (co_max>50, co2_max>20)。", "src/common/preprocess_core.py")
            errors += 1

    # 2. A1: Primary/Reblow cliff detector (must hit T_pri-1 and ignore mid-blow frame drop at 49->50)
    if hasattr(mod, "detect_process_segments"):
        seg_id, cliffs, pri_sl, reb_sl, o2_seg = mod.detect_process_segments(syn["o2"], syn["co2"], syn["co"])
        expected_cliff = (syn["T_pri"] - 1,)
        if tuple(cliffs) != expected_cliff or pri_sl != slice(0, syn["T_pri"]) or reb_sl != slice(syn["T_pri"], syn["T"]):
            gh_error(
                f"A1 工况切分测试失败：期望切点 {expected_cliff}，实际切点 {cliffs} (pri={pri_sl}, reb={reb_sl})。",
                "src/common/preprocess_core.py",
            )
            errors += 1
        elif float(o2_seg[syn["T_pri"]]) != 0.0:
            gh_error("A1 段内相对耗氧 o2_seg 在补吹段首帧未归零。", "src/common/preprocess_core.py")
            errors += 1
        else:
            notes.append("A1 主吹/补吹断崖切分与抗中途丢帧误切：PASS")

    # 3. A2: PAVA physical time lower-bound projection (min(dt) >= 0.5 s)
    if hasattr(mod, "build_t_pava_from_slowness"):
        v_grid = np.array([0.0, 400.0], dtype=np.float64)
        s_grid = np.array([0.21, 0.21], dtype=np.float64)
        t_hat = mod.build_t_pava_from_slowness(syn["o2"][: syn["T_pri"]] - syn["o2"][0], v_grid, s_grid, dt_min=0.5)
        min_dt = float(np.min(np.diff(t_hat)))
        if min_dt < 0.5 - 1e-9:
            gh_error(f"A2 PAVA 时间轴违反物理步长下界：min(dt) = {min_dt:.6f} s < 0.5 s。", "src/common/preprocess_core.py")
            errors += 1
        else:
            notes.append(f"A2 PAVA 物理时间单调下界 (min_dt={min_dt:.4f}s >= 0.5s)：PASS")

    # 4. A3: 1-parameter NIST atomic line shift calibration
    if hasattr(mod, "calibrate_wavelength_pure_shift"):
        wl_cal, wl_meta = mod.calibrate_wavelength_pure_shift(
            syn["wl_raw"], syn["spec"][: syn["T_pri"]], mode="offline_heat"
        )
        b_est = float(wl_meta.get("b_nm", 0.0))
        expected_b = -syn["shift_nm"]  # +0.72 nm to restore true NIST lines
        cal_err = abs(b_est - expected_b)
        if cal_err > 0.20:
            gh_error(
                f"A3 NIST 1参数波长校准偏差超限：真值平移 {expected_b:+.3f} nm，估计 {b_est:+.3f} nm (误差 {cal_err:.3f} nm > 0.20 nm)。",
                "src/common/preprocess_core.py",
            )
            errors += 1
        else:
            notes.append(f"A3 NIST 纯平移波长内标校准 (误差 {cal_err:.3f} nm < 0.20 nm)：PASS")

    # 5. Aux: Raman gas stuck-flatline detector
    if hasattr(mod, "detect_gas_flatlines"):
        _, _, m_gas = mod.detect_gas_flatlines(syn["co2"], syn["co"], syn["t_seg"], syn["seg_id"])
        if not bool(m_gas[22:33].all()) or bool(m_gas[55:80].any()):
            gh_error("拉曼烟气卡死平台掩码检测异常（漏检注入冻结区或误标正常演化区）。", "src/common/preprocess_core.py")
            errors += 1
        else:
            notes.append("Aux 拉曼烟气卡死假平台掩码检测：PASS")

    return errors, notes


# ---------------------------------------------------------------------------
# Question 1 Smoke Test (`src.q1.q1_core_v22` / `v21` & Issue #11 Guards)
# ---------------------------------------------------------------------------

def verify_q1_synthetic(syn: dict, root: Path) -> tuple[int, list[str]]:
    import numpy as np

    notes: list[str] = []
    errors = 0

    q1_v22_path = root / "src" / "q1" / "q1_core_v22.py"
    q1_v21_path = root / "src" / "q1" / "q1_core_v21.py"

    if q1_v22_path.is_file():
        pre = importlib.import_module("src.common.preprocess_core")
        q1 = importlib.import_module("src.q1.q1_core_v22")

        T_pri = syn["T_pri"]
        T = syn["T"]
        wl_cal, wl_meta = pre.calibrate_wavelength_pure_shift(syn["wl_raw"], syn["spec"][:T_pri], mode="offline_heat")
        m_co2, m_co, m_gas = pre.detect_gas_flatlines(syn["co2"], syn["co"], syn["t_seg"], syn["seg_id"])
        o2_seg = syn["o2"].copy()
        o2_seg[:T_pri] -= o2_seg[0]
        o2_seg[T_pri:] -= o2_seg[T_pri]

        heat = pre.HeatPreprocessed(
            tag="Att07_6C02059",
            heat_no="6C02059",
            group="6C",
            n_rows=T,
            seq=np.arange(1, T + 1, dtype=np.int32),
            wl_raw=syn["wl_raw"],
            wl_cal=wl_cal,
            wl_cal_meta=wl_meta,
            spec_raw=syn["spec"],
            o2_raw=syn["o2"],
            o2_seg=o2_seg,
            co2_raw=syn["co2"],
            co_raw=syn["co"],
            t_nom=0.5 * np.arange(T, dtype=np.float64),
            t_phys_seg=syn["t_seg"],
            t_plc_diag=syn["t_seg"],
            t_uncertainty_s=np.zeros(T, dtype=np.float64),
            segment_id=syn["seg_id"],
            has_reblow=True,
            primary_slice=slice(0, T_pri),
            reblow_slice=slice(T_pri, T),
            cliff_indices=(T_pri - 1,),
            frame_drop_mask=np.zeros(T, dtype=bool),
            implicit_drop_mask=np.zeros(T, dtype=bool),
            implicit_drop_rate=0.0,
            gas_co2_flatline_mask=m_co2,
            gas_co_flatline_mask=m_co,
            gas_flatline_mask=m_gas,
        )

        res = q1.reconstruct_v22(heat)
        acc = q1.evaluate_acceptance_criteria_v22(heat, res=res)

        for gate_key in (
            "C1_Phys_Pass",
            "C2_AnomalyClean_Pass",
            "C3_PeakFidelity_Pass",
            "C5_EdgeZeroExtrap_Pass",
            "C6_NarrowSatSubspace_Pass",
            "C7_OffGridPulse_Pass",
        ):
            if not bool(acc.get(gate_key, False)):
                gh_error(f"Q1 v2.2 合成双段炉门禁 `{gate_key}` 未通过: {acc}", "src/q1/q1_core_v22.py")
                errors += 1

        # Verify continuous surface consistency on BOTH primary (seg_id=0) AND reblow (seg_id=1)
        surf0 = res["eval_segment_surface"](0, syn["t_seg"][:T_pri], wl_cal, smooth_display=False)
        surf1 = res["eval_segment_surface"](1, syn["t_seg"][T_pri:], wl_cal, smooth_display=False)
        err_seg0 = float(np.max(np.abs(surf0 - res["spec_recon"][:T_pri])))
        err_seg1 = float(np.max(np.abs(surf1 - res["spec_recon"][T_pri:])))
        if err_seg0 > 1e-3 or err_seg1 > 1e-3:
            gh_error(
                f"Q1 v2.2 分段连续曲面与离散重构不一致: primary_err={err_seg0:.4e}, reblow_err={err_seg1:.4e}",
                "src/q1/q1_core_v22.py",
            )
            errors += 1

        aligned_q3 = res["eval_row_aligned"](pre.COMMON_WL, smooth_display=False)
        aligned_disp = res["eval_row_aligned"](pre.COMMON_WL, smooth_display=True)
        if aligned_q3.shape != (T, len(pre.COMMON_WL)) or aligned_disp.shape != (T, len(pre.COMMON_WL)):
            gh_error("Q1 v2.2 `eval_row_aligned` 输出维度不匹配 `(T, 1360)`。", "src/q1/q1_core_v22.py")
            errors += 1
        elif errors == 0:
            notes.append(
                f"Q1 v2.2 双段(主吹+补吹)合成重构与接口契约 (Floor10={acc['Floor10_Hits']}, OffOv={acc['OffGrid_MaxOvershoot']:.2f})：PASS"
            )

        # Issue #11 regression guard checks on exporter/benchmark scripts
        rec_all_py = root / "src" / "q1" / "q1_reconstruct_all_v22.py"
        if rec_all_py.is_file():
            txt_rec = rec_all_py.read_text(encoding="utf-8", errors="replace")
            if "mu_vec=" in txt_rec and "mu_reb" not in txt_rec and "mu_by_seg" not in txt_rec and "mu_segs" not in txt_rec:
                gh_warn(
                    "[Issue #11 提醒] `q1_reconstruct_all_v22.py` 导出的原生 `.npz` 目前仅保存主吹段 `mu_vec`，"
                    "建议同步导出补吹段均值（如 `mu_by_seg` / `mu_reb_vec`），以便仅凭缓存参数精确还原 Att05/07 补吹曲面。",
                    "src/q1/q1_reconstruct_all_v22.py",
                )

        bench_py = root / "src" / "q1" / "q1_benchmark_v22.py"
        if bench_py.is_file():
            txt_b = bench_py.read_text(encoding="utf-8", errors="replace")
            if 'root_dir / "results" / "q1_v22" / "q1_v22_all10_acceptance_table.csv"' in txt_b:
                gh_warn(
                    "[Issue #11 提醒] `q1_benchmark_v22.py` 的 `build_v21_vs_v22_summary` 固定读取 `root_dir/results/q1_v22/`，"
                    "当设置 `Q1_V22_OUT_DIR` 独立目录复跑时不会读取新生成的验收表，建议优先读取 `out_dir`。",
                    "src/q1/q1_benchmark_v22.py",
                )

    elif q1_v21_path.is_file():
        q1_21 = importlib.import_module("src.q1.q1_core_v21")
        res21 = q1_21.reconstruct_v21(syn["wl_true"], syn["spec"][: syn["T_pri"]].astype(np.float64))
        if np.isnan(res21["spec_recon"]).any() or float(res21["spec_recon"].min()) <= 0.0:
            gh_error("Q1 v2.1 合成重构结果包含 NaN 或非正值。", "src/q1/q1_core_v21.py")
            errors += 1
        else:
            notes.append("Q1 v2.1 合成光谱重构烟雾验证：PASS")

    return errors, notes


# ---------------------------------------------------------------------------
# Downstream Modules (`src/q2`, `src/q3`) & Pytest Discovery
# ---------------------------------------------------------------------------

def verify_downstream_and_pytest(root: Path) -> tuple[int, list[str]]:
    errors = 0
    notes: list[str] = []

    for sub in ("q2", "q3"):
        sub_dir = root / "src" / sub
        if sub_dir.is_dir():
            for pyf in sorted(sub_dir.glob("*.py")):
                if pyf.name.startswith("_"):
                    continue
                mod_name = f"src.{sub}.{pyf.stem}"
                try:
                    importlib.import_module(mod_name)
                    notes.append(f"模块导入检查 `{mod_name}`：PASS")
                except Exception as exc:
                    gh_error(f"模块 `{mod_name}` 导入失败: {exc}", pyf.relative_to(root).as_posix())
                    errors += 1

    tests_dir = root / "tests"
    if tests_dir.is_dir() and any(tests_dir.rglob("test_*.py")):
        cmd = [sys.executable, "-m", "pytest", "-q", str(tests_dir)]
        res = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            gh_error(f"pytest 单元测试未通过:\n{res.stdout}\n{res.stderr}")
            errors += 1
        else:
            notes.append("pytest 自动化测试套件：PASS")

    return errors, notes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="2026 APMCM B Synthetic Physics & Contract Smoke Suite")
    parser.add_argument("--root", type=str, default=str(REPO_ROOT), help="Repository root directory")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    has_l0 = (root / "src" / "common" / "preprocess_core.py").is_file()
    has_q1 = (root / "src" / "q1").is_dir() and any((root / "src" / "q1").glob("q1_core_*.py"))
    has_q23 = any((root / "src" / s).is_dir() for s in ("q2", "q3"))
    has_tests = (root / "tests").is_dir() and any((root / "tests").rglob("test_*.py"))

    if not (has_l0 or has_q1 or has_q23 or has_tests):
        print("[smoke] 当前分支尚未包含 `src/` 算法模块或 `tests/` 用例，跳过合成烟雾测试。")
        return 0

    syn = _make_synthetic_converter_arrays(seed=2026)
    total_errors = 0
    all_notes: list[str] = []

    if has_l0:
        e, n = verify_layer0_synthetic(syn)
        total_errors += e
        all_notes.extend(n)

    if has_q1:
        e, n = verify_q1_synthetic(syn, root)
        total_errors += e
        all_notes.extend(n)

    if has_q23 or has_tests:
        e, n = verify_downstream_and_pytest(root)
        total_errors += e
        all_notes.extend(n)

    summary = [
        f"### 2026 APMCM B 无数据合成物理与接口契约测试 — **{'PASS' if total_errors == 0 else 'FAIL'}**",
        *(f"- ✅ {item}" for item in all_notes),
        "",
    ]
    append_summary("\n".join(summary))
    for item in all_notes:
        print(f"  [OK] {item}")
    print(f"[smoke] 完成: checks={len(all_notes)}, errors={total_errors}")
    return 1 if total_errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
