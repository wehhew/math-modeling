# 数学建模方法讲义（31 章）

版本：v1.0.0（2026-11-25）。本包可完全离线使用，不依赖外网公式或字体 CDN。

这是已经通过正式审核的课程合稿：31 章 Markdown、配套示例脚本与 evidence、离线 HTML、方法索引、学习顺序、来源目录和审核记录。示例多为合成教学数据，用于讲清方法与限制，不是实测结论。

## 从这里开始

1. 解压后进入本目录（能看到 `chapters/`、`examples/`、`html/`）。
2. 阅读离线讲义：用浏览器打开 `html/index.html`。
3. 或阅读 Markdown：`chapters/01_ahp.md` 等 31 个分章，或合集 `docs/math-modeling-course-all.md`。
4. 选方法：`docs/method-index.md`。学习顺序：`docs/learning-suggestions.md`。
5. 运行示例：按 `docs/how-to-run.md`，使用相对路径。不要照抄任何机器绝对路径。

## 运行示例（解压后在本目录执行）

先确认 Python 与 NumPy（本说明不会在你的计算机上安装任何软件）：

```bash
python3 -c "import sys,numpy; print(sys.version.split()[0], numpy.__version__)"
```

Windows：

```bat
py -3 -c "import sys,numpy; print(sys.version.split()[0], numpy.__version__)"
```

若缺少 NumPy，请自行决定是否安装，例如：`python3 -m pip install numpy` 或 `py -3 -m pip install numpy`。

运行一章（Linux / macOS）：

```bash
python3 examples/05_regression.py
```

Windows：

```bat
py -3 examples\05_regression.py
```

全部 31 条相对命令见 `docs/how-to-run.md`。主计算只需 Python 与 NumPy。SciPy 可选，仅用于第 09–12、29 章的对照分支；未安装时脚本会跳过该分支，这是预期行为，不是失败。

审核复跑环境为 Python 3.13.5 与 NumPy 2.5.5。其他平台上浮点末位可能有微小差异。

## 目录结构

```
math-modeling-course-v1.0.0/
  README.md                      本说明（入口）
  manifest.sha256                包内文件 SHA-256 清单
  catalog.json                   31 章目录元数据
  coverage.json                  主题覆盖与交叉检查
  standards.md                   撰写规范（供对照）
  chapters/                      31 篇正文（.md）
  examples/                      31 个可运行示例（.py）
  evidence/                      31 份复算证据（.json）
  html/                          离线讲义（index.html 为目录）
  docs/
    how-to-run.md                相对路径与 Windows 运行命令
    learning-suggestions.md      学习顺序
    method-index.md              方法选择索引
    sources.md                   各章来源汇总
    math-modeling-course-all.md  31 章 Markdown 合集
  reviews/                       正式审核报告与整改关闭记录
  schema/                        证据与章节结构约定
  tools/                         离线 HTML 生成器（可选）
```

完整性核验：在本目录执行 `sha256sum -c manifest.sha256`（Windows 可用 Git Bash，或用其他 SHA-256 工具对照清单）。

## 审核摘要与局限

31 章均已独立复跑并与 evidence 对照。详细结论见 `reviews/final-review.md`。已知局限包括：章内重跑记录可能仍含审核机绝对路径；SciPy 为可选对照；历史来源镜像未必仍可访问（第 03 章已改以可访问文献为主，并把该镜像降为历史记录）；合成示例不能替代实测。

本课程包由审核合稿生成，用于离线学习。
