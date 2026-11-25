# 数学建模团队 Git 协作与 Pull Request 规范

本文档定义了 `math-modeling` 仓库的分支管理、提交信息、Pull Request（PR）编写与代码评审（Code Review）规范，旨在保证建模代码可复现、数据与图表井然有序、论文协作高效不冲突。

---

## 1. 分支管理规范

本仓库采用 **`工作分支 → dev → main`** 两级合入模式：

- **`main` 分支（稳定主干分支）**：始终保持可运行、可编译的阶段性稳定成果或最终提交版本。**禁止直接 `git push`**，仅接受来自 `dev`（或紧急 `hotfix/*`）的 Pull Request。
- **`dev` 分支（先行集成分支 / 日常 PR 默认指向）**：日常团队协作的集成主线。所有建模、数据、绘图与论文工作分支均应**从 `dev` 切出**，开发完成后发起 **Pull Request 指向 `dev`**；待阶段性任务联调验证无误后，再统一发起 `dev → main` 的阶段合并 PR。
- **工作分支命名格式**：`<type>/<scope>-<short-desc>`（全小写、使用连字符 `-` 连接）：
  - `model/q1-arima`：第一问 ARIMA 模型开发
  - `data/preprocess-missing-values`：数据缺失值清洗
  - `viz/q2-sensitivity-heatmap`：第二问灵敏度分析热力图
  - `paper/sec3-model-assumption`：论文第三节模型假设撰写
  - `fix/q1-divide-by-zero`：修复除零异常
  - `docs/update-pr-guide`：更新文档或规范
- **分支生命周期**：工作分支合入 `dev` 后及时删除对应远程分支，保持分支列表整洁；`main` 与 `dev` 为长期保留分支，切勿删除。

---

## 2. Commit 与 PR 标题规范

Commit 信息与 **PR 标题** 统一采用 Conventional Commits 规范（并针对数学建模场景扩展了 `model`、`data`、`viz`、`paper` 类型）：

```text
<type>(<scope>): <简明描述>
```

> 说明：`<scope>` 为可选项（推荐填写），建议标明题号或模块，如 `q1`、`q2`、`q3`、`sensitivity`、`paper`、`ci` 等；冒号后须保留一个英文空格；描述长度控制在 3~100 个字符。

### 允许的 `<type>` 类型

| Type | 含义 | 示例 |
| :--- | :--- | :--- |
| `model` | 数学模型构建、算法实现、超参调优 | `model(q1): 实现多目标规划 NSGA-II 求解器` |
| `data` | 数据清洗、格式转换、特征工程 | `data(raw): 剔除异常样本并插补缺失值` |
| `viz` | 图表绘制、配色调整、可视化输出 | `viz(q2): 输出帕累托前沿高清矢量图` |
| `paper` | 论文正文、公式、摘要、参考文献修改 | `paper(sec4): 补充模型优缺点与推广分析` |
| `feat` | 通用工具函数、评估脚本、自动化能力 | `feat(eval): 新增统一交叉验证评估脚本` |
| `fix` | 代码 Bug、计算错误、公式笔误修复 | `fix(q1): 修正目标函数权重归一化错误` |
| `refactor` | 代码重构（不改变模型输出与核心逻辑） | `refactor(src): 抽离公共数据加载模块` |
| `docs` | README、实验记录、协作规范等文档 | `docs: 完善环境安装与运行说明` |
| `test` | 单元测试、数值一致性校验 | `test(q2): 添加约束满足性断言测试` |
| `chore` | 依赖更新、`.gitignore`、CI 配置等 | `chore(ci): 新增 PR 自动校验工作流` |

---

## 3. Pull Request 编写规范

### 3.1 粒度与时机原则
1. **单一职责**：一个 PR 只做一件明确的事（例如不要把“第一问模型重构”和“论文摘要润色”混在同一个 PR 中）。
2. **小步快跑**：单次 PR 代码有效改动建议控制在 400 行以内，方便队友快速 Review。
3. **尽早发起 Draft PR**：对于耗时较长的模型探索或论文大章节撰写，建议先创建 **Draft PR** 同步思路和中间结果，完成后再点击 *Ready for review*。

### 3.2 内容填写要求
创建 PR 时会自动加载 [.github/pull_request_template.md](.github/pull_request_template.md)，请完整填写：
1. **变更摘要**：说清楚“改了什么”和“为什么这么改”，关联对应题目或 Issue。
2. **可复现性说明**：
   - 给出可直接运行的命令行（如 `python src/q1/solve.py --seed 42`）。
   - 涉及随机抽样、启发式算法或机器学习训练时，必须固定随机种子（如 `random_state=42`）。
   - 列出关键指标对比（如改造前后的误差、目标函数值、运行耗时）。
3. **图表直观呈现**：凡涉及 `viz` 类 PR，必须在 PR 描述中直接贴出生成的图表，方便论文手与建模手无需拉代码即可核查字体大小、坐标轴单位与图例遮挡问题。

### 3.3 严禁提交的内容
- **绝对路径**：代码中禁止出现 `C:\Users\xxx\...` 或 `/Users/xxx/...` 等本机路径，统一基于项目根目录使用相对路径（推荐 `pathlib.Path`）。
- **大体积原始数据与模型权重**：单个文件不得超过 50 MB（CI 将自动拦截）。原始大数据集请通过网盘或团队共享目录分发，并在 `data/README.md` 中注明存放位置与校验信息。
- **临时与编译产物**：如 `__pycache__/`、`.ipynb_checkpoints/`、LaTeX 中间文件（`.aux`, `.log`, `.synctex.gz`）、MATLAB 临时文件（`.asv`）等，确保已在 `.gitignore` 中排除。

---

## 4. Code Review 规范

### 4.1 角色交叉评审要点
- **建模手关注**：数学公式与代码实现是否一致、约束条件有无遗漏、边界情况与灵敏度分析是否合理。
- **编程手关注**：代码可读性、是否可独立复现、有无硬编码路径、计算效率及是否存在潜在数值溢出/数据泄漏。
- **论文手关注**：图表清晰度（字号、中英文符号统一、单位规范）、结论数值与正文表述是否严格对应。

### 4.2 评审评论分级
为避免沟通歧义，建议在 Review 评论前加上标签：
- **`[Blocker]`**：必须修改后才能合并（例如逻辑错误、公式推导有误、代码跑不通、提交了大文件）。
- **`[Suggestion]`**：优化建议（例如变量命名、图表配色改进），作者可酌情采纳并说明理由。
- **`[Nit]`**：微小风格细节（错别字、空行等），不阻塞合并。

### 4.3 响应时效
- **日常训练期**：24 小时内完成首次 Review。
- **比赛冲刺期**：2 小时内响应，紧急 PR 可在群内 `@Reviewer` 提醒。

---

## 5. 合并策略与自动化检查

1. **自动校验**：每次创建或更新 PR 时，GitHub Actions（[.github/workflows/pr-check.yml](.github/workflows/pr-check.yml)）会自动执行以下检查：
   - **PR 标题格式校验**：严格校验 `<type>(<scope>): <描述>`。
   - **PR 描述完整性校验**：检查是否已填写变更摘要，避免空白 PR。
   - **大文件与硬编码路径检测**：拦截超过 50 MB 的新增/修改文件，并对代码中疑似本机绝对路径发出警告。
2. **合并方式**：
   - **工作分支 → `dev`**：推荐默认使用 **Squash and merge**，使 `dev` 分支历史保持线性，一条 commit 对应一个完整 PR，合并后的提交信息须符合第 2 节规范。
   - **`dev` → `main`**：推荐使用 **Create a merge commit**，保留完整阶段性集成历史，避免 `dev` 与 `main` 后续产生重复冲突。
3. **推荐仓库保护规则（仓库管理员配置）**：
   - 如希望新建 PR 时自动默认指向 `dev`，可在仓库 `Settings -> General -> Default branch` 将默认分支切换为 `dev`。
   - 进入仓库 `Settings -> Branches -> Add branch protection rule`（或 `Rulesets`），建议对 `main` 与 `dev` 均开启保护：
     - 勾选 **Require a pull request before merging**（建议至少 1 人 Approve；若为单人演练可设为 0）
     - 勾选 **Require status checks to pass before merging**，并添加 `PR 标题、描述与文件规范检查`（`pr-lint`）作为必过检查项。
