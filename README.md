# math-modeling

**2026 APMCM Problem B（转炉炼钢过程双模态时序信息融合建模）** 团队协作仓库，包含统一物理预处理底座、三道赛题建模与盲测验收代码、标准化指标表、英文论文高清图表与 LaTeX 论文源码。

## 协作与分支流向

本项目采用 **`个人子分支 → 题目特性集成分支 → dev → main`** 两阶段 Pull Request 协作模式：

- 日常子任务开发从对应题目集成分支（如 `model/q1-*`、`model/q2-*`、`model/q3-*`）或 `dev` 切出，验收通过后合入 `dev`；阶段联调稳定后再由 `dev` 发起 PR 合入 `main`。
- 完整协作与评审规范：见 [CONTRIBUTING.md](CONTRIBUTING.md)
- PR 提交模板：见 [.github/pull_request_template.md](.github/pull_request_template.md)
- PR 自动化质量门禁：见 [.github/workflows/pr-check.yml](.github/workflows/pr-check.yml)

## 推荐目录结构

```text
math-modeling/
├── .github/
│   ├── pull_request_template.md     # PR 提交模板
│   ├── scripts/                     # 本地/云端同源 CI 校验、合成物理测试与四层门禁审计脚本
│   │   ├── ci_guard.py              # 标题/分支流向/禁入库文件/本机路径/语法/论文图表检查
│   │   ├── smoke_apmcm_b.py         # 无外部数据合成转炉物理与接口契约烟雾测试
│   │   └── audit_results_gates.py   # 已入库 results/ 四层答案合格门禁审计 (L0/Q1/Q2/Q3)
│   └── workflows/
│       └── pr-check.yml             # GitHub Actions 多阶段智能 PR 质量门禁
├── src/
│   ├── common/                      # 第 0 层三问共享物理底座 (preprocess_core.py)
│   ├── q1/                          # 问题一：火焰光谱异常剔除与分段保形连续 3D 重构
│   ├── q2/                          # 问题二：保单调微积分、氧碳机理与变流率 FOPDT 时滞辨识
│   └── q3/                          # 问题三：双模态动态对齐与纯光谱跨炉软门控实时预测
├── results/                         # 各层自动化验收门禁表、消融对比表与交付 CSV/JSON（不含 .npz）
├── figures/                         # 论文用全英文高清图表（PDF/SVG 矢量图或 >=300 DPI PNG）
├── docs/                            # 赛题剖析、无上下文独立同行评审与终稿定稿方案
├── paper/                           # 英文论文 LaTeX 源码与文献知识库
├── CONTRIBUTING.md                  # 团队 Git、PR 与四层门禁规范
└── README.md
```

> **数据存放约定**：官方 10 个炉次原始附件（`.xlsb`，含官方修正版 `Attachment 1`）与本地高速缓存（`.npz`）严禁提交入库，统一通过环境变量 `APMCM_RAW_DIR` / `APMCM_CACHE_DIR` 或仓库同级共享目录读取，由 `src/common/preprocess_core.py` 自动执行 SHA-256 与轻指纹防呆核验。

## 快速开始

```bash
# 1. 同步目标集成分支（dev 或对应题目特性分支）并切出个人功能分支
git checkout dev
git pull origin dev
git checkout -b model/q2-fopdt-delay

# 2. 本地一键运行 PR CI 全量门禁预检（文件红线 + 零绝对路径 + 合成烟雾测试 + 结果表审计）
python .github/scripts/ci_guard.py local

# 3. 遵循 Conventional Commits 提交并推送发起 PR
git add .
git commit -m "model(q2): 实现积分反演保单调微分与变流率FOPDT时滞辨识"
git push -u origin model/q2-fopdt-delay
```

## 已集成模块与复现命令（`seed=2026`）

当前分支已集成并通过全量四层门禁的核心模块：

- **第 0 层统一物理底座（`v2.0` A+ 双轨）**：[`src/common/preprocess_core.py`](src/common/preprocess_core.py) — 官方 10 炉 `.xlsb`/`.npz` SHA-256 校验（含官方修正版 `Att01_6B03205`）、主吹/补吹断崖切分（`Att05@751`、`Att07@1434`）、PAVA 保单调物理时间重建（`min dt >= 0.5 s`）、1 参数 NIST 原子谱线校准与跨炉公共网格 `COMMON_WL (343.0–1022.5 nm)`。
- **问题一（`v2.2` WLR-PCHIP-FBS）**：[`src/q1/q1_core_v22.py`](src/q1/q1_core_v22.py)、[`src/q1/q1_plot_phase3.py`](src/q1/q1_plot_phase3.py) — 列白化低秩完备、分位数动态黑帧多轮锚点修复、右删失活跃集子空间投影、`C^{1,2}` 分段连续曲面及全 10 炉 300 DPI 英文 3D 连续光谱曲面（`C1–C7` 10/10 PASS）。
- **问题二（`v2.2` 因果保单调微积分与变流率 FOPDT）**：[`src/q2/q2_core_v20.py`](src/q2/q2_core_v20.py)、[`src/q2/q2_run_all_v20.py`](src/q2/q2_run_all_v20.py) — 步长归一化有界 Newton-KKT 保单调重构（`N4`, `lam*=0.025`）、无模型脉冲分组单调检验（Stage A）、质量守恒积分型变流率 FOPDT 时滞辨识（`dτ/dQ < 0`, `Q2-G1~G6` 6/6 PASS）及下游契约 [`results/q2_v20/q2_delay_q3_contract.json`](results/q2_v20/q2_delay_q3_contract.json)。
- **问题三（`H-EB-MoE` 双模态对齐与跨炉实时预测）**：[`src/q3/q3_core.py`](src/q3/q3_core.py)、[`src/q3/q3_run_all.py`](src/q3/q3_run_all.py)、[`src/q3/q3_plot_all.py`](src/q3/q3_plot_all.py) — 严格零泄漏 10×9 嵌套留一炉交叉验证（`10×9` Nested LOHO）、Rocke-Durbin 方差稳定化与 Sobolev $W_2^2$ 谱线-连续谱分离、因果熄火软门控 $g_{\text{fire}}(t)$ 与光学燃耗进度 $\tau_{\text{burn}}(t)$、双通道非负 $(Q_{\text{CO}}, Q_{\text{CO}_2})$ 守恒预测及零标签经验贝叶斯层次软门控混合专家（`H-EB-MoE`），全量门禁 `Q3-G1~G7`（7/7 PASS）及标准化表/图输出至 [`results/q3/`](results/q3/)（含 [`results/q3/q3_gates_verification_report.csv`](results/q3/q3_gates_verification_report.csv) 与 6 张 300 DPI 英文论文图）。

```bash
# 指定本地共享数据集 / 缓存目录（.xlsb 与 .npz 严禁入库）
export APMCM_RAW_DIR=/path/to/raw_xlsb
export APMCM_CACHE_DIR=/path/to/cache_npz

# 1. 第 0 层底座 L0-C1~C5 全量自检
python -m src.common.preprocess_core --verify

# 2. 问题一 v2.2 全 10 炉重构、双基准盲测、纯真实数据留出盲测与 14 张 300 DPI 论文图生成
python -m src.q1.q1_reconstruct_all_v22
python -m src.q1.q1_benchmark_v22
python -m src.q1.q1_real_holdout_cv
python -m src.q1.q1_plot_phase3 --out-dir results/q1_v22 --figure-dir results/q1_v22/figures

# 3. 问题二 v2.2 全 10 炉（12 段）微积分重构、FOPDT 时滞辨识、可辨识性审计与 14 张图输出
python -m src.q2.q2_run_all_v20
python -m src.q2.q2_diagnostic_supplement

# 4. 问题三 H-EB-MoE 全 10 炉严格零泄漏 LOHO 建模、Q3-G1~G7 门禁校验与 6 张论文图输出
python -m src.q3.q3_run_all
```
