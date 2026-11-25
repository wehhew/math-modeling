# 数模数据画像与算法选型（本地 v1.0.6）

这是一个在你自己电脑上运行的小工具。它读取 CSV 或 xlsx，做数据画像，并在预算内实际比较一部分候选方法。比较结果是多维参考：性能、速度、可解释性可以各自不同，帕累托集里可以同时留下多个方法。工具不宣布绝对最优，也不把不同任务的指标合成一个“准确率”。

解释文字由本次运行的证据填进固定模板，不是大模型服务，不需要 API 密钥，也不会把表格上传到别处。

31 章讲义在 `knowledge/course/`。方法卡、画像 schema 和选型记录 schema 在 `knowledge/selection/`。链接都是相对路径，拷走整个文件夹即可离线阅读。

## 前置条件

- Windows 10/11，或任意能跑 Python 的系统
- 已安装 Python 3.10、3.11 或 3.12 其中之一。默认的 Python 3.14 不会被启动脚本使用
- 不需要商业软件，也不用管理员权限修改系统 Python
- 兼容范围写在 `requirements.txt`。本环境实测版本写在 `requirements.lock.txt`（Linux，Python 3.12）

## 快速开始（Windows）

双击项目根目录的 `启动本地工具.bat`。

`启动本地工具.bat` 只负责挑选 3.12、3.11 或 3.10（`py -3.12` / `py -3.11` / `py -3.10`，以及 `uv python find`），然后在项目目录里执行 `tools\launch_install.py`。它不把带结尾反斜杠的 `%~dp0` 放进 `for /f` 的引号里。默认的 `python` 和 `py -3` 不会被调用，因此不会误用 Python 3.14。

安装、复用虚拟环境、选择下载源和启动网页都在 `tools\launch_install.py` 里。网页进程用参数列表启动，不再调用 `os.execv`，因此路径里的空格不会把解释器路径拆开。子进程失败时启动器返回非 0，bat 用 `exit /b` 原样传出这个退出码。已有 `.venv` 若是 3.10、3.11 或 3.12 就复用，不重建、不删除。没有虚拟环境时才会新建。版本不对就停下来，也不删除。脚本为自己启动的进程设置 `PYTHONUTF8=1`。依赖说明是纯 ASCII，pip 用 GBK 打开也不会因 `0xAE` 失败。安装前只读显示当前 pip 索引。直接回车沿用该索引；输入 `P` 则只在这一次使用 `https://pypi.org/simple`，并带 `--timeout 60 --retries 5`。不修改、不删除 `pip.ini`。路径可以含中文和空格。不安装新的 Python，也不申请管理员。

本环境没有 Windows，所以没有实际运行这个 bat。Python 3.11 的轮子依据是 PyPI 文件名：锁定的 numpy 2.2.6 与 scipy 1.15.3 同时有 `cp311` 的 `win_amd64` 和 manylinux 轮子；pandas 2.3.3、scikit-learn 1.7.2 也有 `cp311` 的 `win_amd64` 轮子。这些版本已在本机 Python 3.12 上安装并跑完测试。numpy 2.3 以上和 scipy 1.16 以上当时没有 cp311 的 Windows 轮子，所以不在依赖范围内。

然后浏览器打开：

```text
http://127.0.0.1:8765
```

服务只绑定 `127.0.0.1`。其他监听地址会被拒绝。

## 命令行

Windows 上不要用默认的 `python` 或 `py -3`（那会落到 3.14）。命令行请点名解释器，例如父验收用的 3.11：

下面的命令本身就能在中文 Windows 上使用。依赖文件没有非 ASCII 字符，因此不必先手动设置 `PYTHONUTF8`。若当前镜像超时，把安装那一行换成带官方索引的那一行即可，这不会写入 `pip.ini`。

```text
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --timeout 60 --retries 5 -r requirements.txt
.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --timeout 60 --retries 5 -r requirements.txt
.venv\Scripts\python.exe -m mmsel.cli serve --host 127.0.0.1 --port 8765
```

已有合格的 `.venv` 时不要再执行第一行。`启动本地工具.bat` 会自己判断复用还是新建。

不打开网页也可以跑合成回归示例：

```text
.venv\Scripts\python.exe -m mmsel.cli run --csv demos/regression_mixed.csv --encoding utf-8 --task regression --roles-json "{\"编号\":\"identifier\",\"手机\":\"sensitive\",\"城市\":\"feature\",\"x1\":\"feature\",\"x2\":\"feature\",\"常数列\":\"ignore\",\"分组\":\"group\",\"目标\":\"target\"}" --spec-json "{\"seed\":20261125,\"budget_sec\":20}" --out exports/regression
```

评价和优化使用 JSON，不从普通表猜测模型：

```text
.venv\Scripts\python.exe -m mmsel.cli evaluate --json demos/evaluation_matrix.json --out exports/eval
.venv\Scripts\python.exe -m mmsel.cli optimize --json demos/lp_feasible.json --out exports/lp
```

Linux / macOS 使用 `启动本地工具.sh`。它同样只挑选 3.12、3.11 或 3.10，然后执行 `tools/launch_install.py`。

## 合成示例

`demos/` 里全是脚本生成的假数据，说明见 `demos/README.md`。重新生成：

```text
python tools/build_demos.py
```

网页上的「载入合成回归示例」会走完：导入、确认字段、画像、多候选比较、导出。分类、时序、聚类、评价和规划也有对应示例。

## 读入与画像

- CSV 必须显式选择 `utf-8`、`utf-8-sig` 或 `gb18030`。编码不对会报错，不会偷偷猜。
- xlsx 先列出各工作表预览。选定一张后才分析，不会自动 join。连接必须给出键，并在看到重复键和行数膨胀后再次确认。
- 含公式的工作簿整本拒绝。不执行公式，也不采用公式缓存值。不打开 xlsm/xls/xlsb，不接收 pickle。单元格文字只当数据。
- 画像包含行数、类型、缺失率、重复、常数、分位数、偏度、类别基数，以及 IQR 离群标记。离群不删除。相关处写明不是因果。
- 敏感列和标识符默认不把原值写进摘要。预览最多 5 行，原值需要单独勾选。
- 不根据缺失图案宣称缺失机制，也不凭曲线宣称真实季节。季节基线只有在你填写周期时才运行。
- 目标、特征、标识符、时间、分组、忽略、敏感都要你确认。编号不会自动变成连续特征，时间列默认不进特征。

默认上限：文件 8 MB，8000 行，80 列。超过就拒绝。行数超过 2500 时，计数仍用全量，分位数、偏度和相关会标明抽样。

## 实跑与不实跑

| 任务 | 默认可执行 | 不排实跑名次 |
| --- | --- | --- |
| 回归 | 均值基线、线性回归、岭回归、回归树、随机森林 | 支持向量回归和小型 MLP 需打开开关。受行数和预算限制 |
| 分类 | 多数类基线、逻辑回归、线性 SVM、分类树、随机森林 | 小型 MLP 可选。排序用平衡准确率 |
| 时序 | 朴素一步基线；你给出周期且够两个周期时的季节基线；只用过去目标的滞后岭回归和滞后树 | 禁止随机交叉验证，也不用未来目标。神经网络预测不进实跑名次 |
| 聚类 | K-means（多起点）、DBSCAN；行数不超过 800 时再跑层次聚类 | 轮廓系数不是分类准确率。失败结果不进名次 |
| 评价 | 显式方向和权重的 TOPSIS、极差加权和；有判断矩阵则做 AHP；有隶属度则做模糊合成 | 没有方案真值，不能用精度说某种评价更好。灰色关联不实跑 |
| 优化 | 你提交的线性规划、整数规划、0-1 规划 | 报告可行、不可行、无界、超时或未证最优，以及连续松弛界和差距。非线性规划、多目标和元启发式只作理论候选 |
| 图、机理 | 不实跑 | 给出还缺的结构（顶点、边、权、方程、规则等）和讲义，不编排名 |

逻辑回归、岭回归、DBSCAN、层次聚类和加权和是可执行扩展或配套，不是 31 章全部自动实现。记录里的 `lecture_chapter_exact` 会标明它是不是独立讲义方法。

监督任务先留出最终测试。名次来自训练内验证。测试只对已冻结的性能、速度、可解释性候选做一次检查，不回头重排。样本不够就停止，并写明没有伪 CV。有时间或分组时禁止随机按行切分。两者冲突时默认停下来解释，除非你显式确认。

填补、缩放和独热编码在 Pipeline 里只对训练折拟合。未知类别忽略。高基数类别列会被排除并说明。

可选加权总分会显示权重和“只在本次候选内部缩放”。耗时随机器变化。折间标准差不是置信区间，工具不编造置信区间。

导出的选型记录符合 `knowledge/selection/selection-record.schema.json`，包含估计器、种子、划分、训练行数、样本哈希、包版本和指标。人审默认未完成。

## 限制

- 这不是 31 种算法的全自动平台。马尔可夫、插值、灰色关联、最短路、旅行商、最小生成树、最大流、微分方程、元胞自动机、蒙特卡洛、非线性规划和元启发式不会被排成实跑名次。
- 不能从一张普通业务表猜出优化模型或图。
- 默认模型很小（森林 30 棵树、深度有限，预算默认 20 秒、最多 90 秒），适合选型参照，不是调参冠军。
- 数据只在本次进程内存里。导出的是画像和选型记录。
- 失败时的网页响应不包含堆栈。
- 开发测试是在云端 Linux 上完成的。程序没有被写进你的 Windows 电脑，需要你自行拉取或拷贝后再运行。

## 测试

```text
python -m pip install -r requirements-dev.txt
python -m pytest
```

## 目录

```text
mmsel/                  核心、命令行、网页
knowledge/selection/    方法卡与 schema
knowledge/course/       31 章离线讲义
demos/                  合成数据
tests/                  测试
启动本地工具.bat         Windows 启动
启动本地工具.sh          Linux / macOS 启动
```
