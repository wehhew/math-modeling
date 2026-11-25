# math-modeling

数学建模项目协作仓库，包含建模代码、数据处理脚本、可视化图表与论文协作文档。

## 协作规范

本项目采用 **`工作分支 → dev → main`** 的 Pull Request 协作模式：日常开发 PR 统一指向先行分支 `dev`，阶段性联调稳定后再由 `dev` 发起 PR 合入 `main`。

- 完整 PR 与协作规范：见 [CONTRIBUTING.md](CONTRIBUTING.md)
- PR 模板：见 [.github/pull_request_template.md](.github/pull_request_template.md)
- 自动校验工作流：见 [.github/workflows/pr-check.yml](.github/workflows/pr-check.yml)

## 推荐目录结构

```text
math-modeling/
├── .github/
│   ├── pull_request_template.md   # PR 提交模板
│   └── workflows/
│       └── pr-check.yml           # PR 标题、描述与大文件自动校验
├── data/                          # 数据说明与小型示例数据（大体积原始数据不入库）
├── src/                           # 核心建模与数据处理代码（按题号/模块拆分）
├── notebooks/                     # 探索性分析 Jupyter Notebooks
├── figures/                       # 论文用高质量图表（建议矢量图 PDF/SVG 或高 DPI PNG）
├── paper/                         # LaTeX / Word 论文源文件
├── CONTRIBUTING.md                # 团队 Git 与 PR 协作规范
└── README.md
```

## 快速开始

```bash
# 1. 同步先行分支 dev
git checkout dev
git pull origin dev

# 2. 从 dev 创建功能/题目分支
git checkout -b model/q1-baseline

# 3. 提交变更（遵循 Conventional Commits 规范）
git add .
git commit -m "model(q1): 构建第一问基线回归模型"

# 4. 推送并在 GitHub 发起指向 dev 的 Pull Request
git push -u origin model/q1-baseline
```
