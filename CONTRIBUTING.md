# 数学建模团队 Git 协作与 Pull Request 规范

本文档定义了 `math-modeling`（2026 APMCM Problem B 转炉炼钢双模态时序信息融合建模）仓库的分支管理、提交信息、Pull Request（PR）编写、代码评审与自动化 CI 门禁规范，确保**代码零本机路径可复现、四层物理与统计验收门禁全绿、图表与英文论文高效协同**。

---

## 1. 两阶段分支管理规范

本仓库采用 **`个人子分支 → 题目特性集成分支 → dev → main`** 两阶段合入模式：

```text
个人子任务分支 (data/* , model/* , fix/* , viz/* , paper/*)
        │  ① 发起 PR 指向各题独立特性集成分支（如 model/q1-wlr-we-fbs-v21），逐项 Review 验收
        ▼
  题目特性集成分支（model/q1-* / model/q2-* / model/q3-*）
        │  ② 单题门禁全绿 + 论文图定稿 + 全员签字后，统一发起 1 次集成 PR
        ▼
       dev （团队总集成分支，日常默认分支，始终保持干净可运行）
        │  ③ 三问联调与论文定稿通过后，Merge Commit 合入主干
        ▼
       main （最终稳定交付分支，严禁直接 push，CI 硬阻断非 dev/hotfix 来源的 PR）
```

- **工作分支命名格式**：`<type>/<scope>-<short-desc>`（全小写、使用连字符 `-` 连接）：
  - `data/common-preprocess-core`：第 0 层三问共享物理底座
  - `model/q1-wlr-pchip-fbs-v22`：问题一 v2.2 分段保形连续重构
  - `model/q2-fopdt-delay`：问题二保单调微积分与变流率 FOPDT 时滞辨识
  - `viz/q1-3d-surfaces-phase3`：问题一全 10 炉英文 3D 连续光谱曲面图
  - `paper/sec4-q2-mechanism`：英文论文第四节机理与方程撰写
- **重要提示（避免孤立空分支漏跑 CI）**：新建题目特性集成分支时，建议直接从 `dev` 切出（`git checkout -b model/q2-main dev`）以自动继承 `.github/` CI 工作流；若历史特性分支使用 `--orphan` 创建，请执行一次 `git checkout dev -- .github .gitignore` 同步 CI 门禁配置，确保向该特性分支发起的子 PR 自动触发 GitHub Actions 校验。

---

## 2. Commit 与 PR 标题规范

Commit 信息与 **PR 标题** 统一采用 Conventional Commits 规范：

```text
<type>(<scope>): <简明描述>
```

> 说明：`<scope>` 推荐标明题号或模块（如 `common`、`layer0`、`q1`、`q2`、`q3`、`literature`、`ci`、`sec3`）；英文冒号后须保留一个空格；描述长度控制在 3~100 个字符。

| Type | 含义 | 示例 |
| :--- | :--- | :--- |
| `model` | 数学模型构建、算法实现、超参调优 | `model(q1): 实现问题一v2.2分段保形重构并通过C1-C7验收` |
| `data` | 第 0 层底座、数据清洗、校准与特征工程 | `data(common): 实现第0层统一物理底座preprocess_core(v2.0)` |
| `viz` | 论文图表绘制、英文图注与配色优化 | `viz(q1): 输出全10炉inferno配色英文3D连续光谱图` |
| `paper` | 英文论文正文、公式、摘要、文献库整理 | `paper(literature): 补充转炉SVR/ELM/DNN文献综述与索引` |
| `feat` | 通用工具函数、评估框架、自动化脚本 | `feat(eval): 新增10折留一炉(LOHO)统一评估器` |
| `fix` | 代码 Bug、物理边界错误、公式笔误修复 | `fix(q1): 补齐原生缓存补吹段均值导出与输出目录读取` |
| `refactor` | 代码重构（不改变模型输出与核心逻辑） | `refactor(q2): 抽离积分FOPDT公共算子` |
| `docs` | README、同行评审报告、方案定稿文档 | `docs(q2): 新增问题二v2终稿方案与三方核对纪要` |
| `test` | 合成真值盲测、物理守恒断言与单元测试 | `test(q2): 添加氧枪流量-时滞严格单调递减断言` |
| `chore` | 依赖更新、`.gitignore`、CI 配置等 | `chore(ci): 升级四层赛题门禁与合成物理烟雾测试CI` |

---

## 3. Pull Request 编写与代码红线

### 3.1 粒度与流程原则
1. **单一职责与小步快跑**：一个 PR 聚焦一个明确子任务；非阶段集成 PR 的有效代码改动建议控制在 **400 行以内**（超出时 CI 会发出拆分提醒）。
2. **善用 Draft PR**：探索期可先提 **Draft PR** 同步思路（Draft 阶段描述未填完仅提示不阻断，但文件与路径红线照常严格拦截；点击 *Ready for review* 后自动切换为完整严格校验）。
3. **可复现与可视化契约**：
   - 凡修改 `src/` 或 `scripts/` 下 `.py` 代码的建模/数据 PR，**必须在 PR 描述中写出可直接运行的复现命令**（CI 自动校验），并统一固定随机种子 `SEED_DEFAULT = 2026`。
   - 凡 `viz` 类或新增 `figures/` 图表的 PR，请在描述中直接粘贴图片预览（APMCM 论文要求全英文图注，3D 曲面推荐统一 `inferno` 配色，分辨率 `>= 300 DPI` 或 PDF/SVG 矢量图）。

### 3.2 严禁入库的四条硬红线（CI 0 容忍自动拦截）
1. **零本机绝对路径（对齐 `L0-C5`）**：源码、配置与 Notebook（含输出单元格）中严禁出现 `F:\...`、`C:\...`、`/Users/...`、`/home/...` 等本机路径，统一通过 `pathlib.Path` 相对路径或环境变量（`APMCM_RAW_DIR` / `APMCM_CACHE_DIR`）解析。
2. **零原始大数据集与二进制缓存**：严禁提交 `.xlsb`、`.npz`、`.npy`、`.pkl`、`.h5`、`.pt`、`.pth` 等数据/缓存/权重文件（注：本赛题单个 `.xlsb`/`.npz` 虽为 `3.6~23 MB < 50 MB`，同样按扩展名硬拦截），且任何单文件不得超过 `50 MB`。原始附件通过团队共享目录分发，由 `preprocess_core.py` 内置 SHA-256 与轻指纹校验（确保使用官方修正版 `Att01_6B03205`）。
3. **零编译与系统垃圾文件**：严禁提交 `__pycache__/`、`*.pyc`、`.ipynb_checkpoints/`、LaTeX 中间产物（`.aux`, `.fdb_latexmk`, `.synctex.gz`）、Office 锁文件（`~$*`）及未解决的 Git 冲突标记（`<<<<<<<`）。
4. **零违背赛题物理红线的结果表**：入库 `results/` 下的验收表与指标表必须无 `NaN/Inf`，且满足赛题硬约束（如 `L0-C1~C5`、`Q1 C1~C7`、问题二 **`dτ/dQ_O2 < 0` 氧枪流量越大时滞越小**、问题三全 10 炉验证覆盖）。

---

## 4. 角色交叉 Code Review 规范

- **建模手关注**：数学公式与代码实现一致性（如段内时间轴 `t_phys_seg` 不跨补吹断崖连线积分、Q2 碳摩尔守恒与变流率积分 FOPDT、Q3 尾端右删失区间隔离）。
- **编程手关注**：独立目录复现一致性（环境变量指定输出目录时不误读旧表）、缓存字段完备性（主吹与补吹参数齐全）、无潜在时间/目标泄漏（Q3 推理期严禁偷读 `O2` 或未来帧）。
- **论文手关注**：全英文图注拼写与物理单位（`nm`, `s`, `m³`, `m³/s`）、指标表数值与正文叙述严格一致。
- **评论分级标签**：`[Blocker]`（必改阻塞项）、`[Suggestion]`（优化建议）、`[Nit]`（微小细节）。

---

## 5. 自动化 PR CI 门禁体系与本地自检

每次创建、编辑、更新 PR 或将 Draft 转为 Ready 时，[.github/workflows/pr-check.yml](.github/workflows/pr-check.yml) 会按变更路径智能运行四级流水线：

1. **`pr-lint`（PR 标题、描述与文件规范检查，必跑 ~8s）**：
   - 校验 Conventional Commits 标题、两阶段分支合入流向（拦截直推 `main`）、PR 描述与复现命令完整性；
   - 拦截 `.xlsb`/`.npz` 等禁入库格式、`>50 MB` 文件、合并冲突标记以及源码中的本机绝对路径（`L0-C5`）。
2. **`model-and-code-verify`（算法契约、合成物理盲测与结果门禁验证，触及代码或 `results/` 时触发）**：
   - Python 全量语法编译、`ruff` 致命未定义变量/语法错误扫描与随机种子（`2026`）可复现性检查；
   - **2026 APMCM B 无外部数据合成物理测试**（[.github/scripts/smoke_apmcm_b.py](.github/scripts/smoke_apmcm_b.py)）：在无 `.xlsb/.npz` 的云端 Runner 上自动构造含死像元、热像素、黑帧、闪帧、窄饱和与主吹/补吹断崖的合成炉次，实测验证 `preprocess_core`（A1/A2/A3/卡死掩码）与 `q1_core`（`C1~C7` 及双段连续曲面接口），并自动执行 `pytest`；
   - **已入库 `results/` 四层门禁审计**（[.github/scripts/audit_results_gates.py](.github/scripts/audit_results_gates.py)）：自动核验 `layer0`、`q1`、`q2`（含 `dτ/dQ < 0` 物理单调性硬红线）、`q3`（全 10 炉覆盖与门禁状态）全部 CSV/JSON 交付物。
3. **`paper-and-viz-check`（论文源码、文献库与图表资产检查，触及 `paper/`、`figures/`、图表或 JSON 时触发）**：
   - 校验文献与契约 `.json` 合法性、PNG/SVG/PDF 文件完整性与论文插图分辨率、LaTeX `\begin/\end` 环境闭合性、缺失插图引用与 BibTeX 重复键。
4. **`ci-gate`（PR 质量门禁总览）**：汇总全部子任务状态并生成可视化 Markdown 评审报告（Step Summary）。

### 推送前一键本地 CI 预检（强烈推荐）

在 `git push` 发起 PR 前，可在仓库根目录一键运行与云端完全同源的本地门禁检查（耗时约 2~5 秒）：

```bash
python .github/scripts/ci_guard.py local
```
