# Q1 v2.2 复现指南

本指南对应问题一 WLR–PCHIP–FBS 团队版本。以 `model/q1-wlr-we-fbs-v21` 上合入 PR #10 和 PR #12 的版本为基准（起点 `936df23`），从仓库根目录运行以下命令。

## 1. 环境与官方数据

参考复验环境为 Python 3.12.10、NumPy 2.5.5、SciPy 1.18.1、pandas 3.1.1、python-calamine 0.9.1。可以先用独立环境安装同版本依赖：

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install numpy==2.5.5 scipy==1.18.1 pandas==3.1.1 python-calamine==0.9.1
```

准备竞赛官方十份 `.xlsb`。将官方修正版附件 1 命名为 `Attachment 1. Heat No. 6B03205.xlsb`，放在另外九份文件所在目录。校验值为 `8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c`。代码中的数据清单含其余九份文件的名称和校验值，输入文件及生成的 NPZ 缓存均放本地。

```powershell
$env:APMCM_RAW_DIR = "<十份官方 XLSB 所在目录>"
$env:APMCM_CACHE_DIR = Join-Path $PWD "data/q1_v22_cache"
$env:Q1_V22_OUT_DIR = Join-Path $PWD "data/q1_v22_rerun"
$env:OPENBLAS_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
```

在 Bash 中用 `export NAME="value"` 设置相同变量，虚拟环境的 Python 路径为 `.venv/bin/python`。命令行 `--out-dir` 优先于 `Q1_V22_OUT_DIR`，后者优先于 `Q1_OUT_DIR`。使用命令行参数时，重构和盲测应传入同一个输出目录。

## 2. 按顺序运行

```powershell
& $python -m src.common.preprocess_core --verify --out-dir data/layer0_v22_rerun
& $python -m src.q1.q1_reconstruct_all_v22 --verify
& $python -m src.q1.q1_benchmark_v22
```

第一步会检查可用的原始 XLSB 并在缓存缺失时生成 NPZ。首次解析十份 XLSB 会计入 L0-C5 的耗时，可能超过 1.5 秒。若首次仅 L0-C5 因耗时失败，确认其余四项通过后，使用已生成的缓存再次执行第一步。耗时依赖硬件和磁盘，复验记录保留首次和缓存复跑的结果。若数据指纹或任一数值门禁失败，先检查对应输入和日志再继续。

第三步的半合成盲测使用固定随机种子 2026。版本对比读取第二步生成的 v2.2 验收表和仓库随附的 v2.1 基准表。

合入版从空缓存复验时，首次建缓存耗时 11.247 秒。使用该缓存再复跑，底座加载耗时 0.782 秒且 5/5 通过。随后十炉 C1–C7 全部通过，半合成盲测黑帧 F1 为 96.10%。

## 3. 核对结果

| 产物 | 核对项 |
| --- | --- |
| `data/layer0_v22_rerun/l0_gates_report.csv` | L0-C1–C5。修正版附件 1 的 CO 最大值为 59.04，附件 5 与 7 各识别一个补吹段。 |
| `q1_v22_all10_acceptance_table.csv` | 十炉 `Overall_Pass` 均为真。列 `C1_*` 至 `C7_*` 对应七项门禁。 |
| `q1_v22_blind_benchmark_comparison.csv` | 六个方法。v2.2 的干净像素 RMSE 为 20.29，黑帧 F1 96.10% 见运行日志。 |
| `q1_v22_vs_v21_summary.csv` | 横向对照十炉，`Time_s_v22` 来自本次生成的验收表。 |
| `q1_v22_downstream_q3_feasibility.csv` | 公共波长网格上的下游可行性检查。 |

除底座结果外，上表 CSV 均位于 `Q1_V22_OUT_DIR`。与仓库参考表对照时，运行耗时单独记录。黑帧 F1 来自种子固定的半合成测试。真实十炉的验收判定以 C1–C7 为准。

## 4. 两套输出和缓存核对

- `recon_display_q1_npz/` 为 Q1 平滑展示，`t_plot_30s` 仅用于可视化，补吹前的 30 秒是显示间隔。
- `recon_aligned_q3_npz/` 为 Q3 保脉动数据，在 343.0–1022.5 nm 公共网格上对齐，`spec_aligned_net` 已扣暗基线。用 `seq` 复核逐帧对应关系，用 `segment_id` 和 `t_phys_seg` 识别各段的物理时钟。
- `recon_native_npz/` 是原生参数缓存。对每个 `segment_ids[i]`，使用对应的 `segment_mu_vecs[i]` 和该段的 `c_full @ psi_basis` 还原 `spec_recon`，使用 `c_display` 还原 `spec_display`。附件 5 的段长为 752+23，附件 7 为 1435+120。与存储矩阵比较时按 float32 存储精度核对。
