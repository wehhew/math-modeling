# 如何运行各章示例

在课程根目录（与 `examples/`、`chapters/` 同级，本工具中是 `knowledge/course/`）打开终端。请使用下面的相对路径命令，不要使用任何机器绝对路径。

## 环境

- 推荐 Python 3.13，3.10 及以上通常可用。
- 必需第三方库：NumPy（审核环境为 2.5.5）。
- 可选：SciPy（仅第 09–12、29 章的对照分支；本包主结果不依赖它。未安装时脚本会跳过该分支并标明 not_run / skipped）。
- 不要求、本包示例也不调用 scikit-learn。
- **本说明只告诉你如何检查或自行安装依赖，不会在你的计算机上执行安装。**

检查：

```bash
python3 -c "import sys,numpy; print(sys.version.split()[0], numpy.__version__)"
```

Windows（已安装 Python 启动器时）：

```bat
py -3 -c "import sys,numpy; print(sys.version.split()[0], numpy.__version__)"
```

若缺少 NumPy，由你在自己的环境执行（示例，需你本人确认后再运行）：`python3 -m pip install numpy` 或 `py -3 -m pip install numpy`。

## 运行一条示例

Linux / macOS / Windows Git Bash 或 PowerShell 中也可以用正斜杠：

```bash
python3 examples/05_regression.py
```

Windows cmd 或建议的启动器写法：

```bat
py -3 examples\05_regression.py
```

脚本向标准输出打印 JSON 或核对文本，不写其他课程文件、不访问网络。浮点末位在不同平台上可能有极小差异，以各章 evidence 中的说明为准。

## 31 个脚本的相对命令

| 章 | Linux/macOS | Windows |
| --- | --- | --- |
| 01_ahp | `python3 examples/01_ahp.py` | `py -3 examples\01_ahp.py` |
| 02_fuzzy | `python3 examples/02_fuzzy.py` | `py -3 examples\02_fuzzy.py` |
| 03_topsis | `python3 examples/03_topsis.py` | `py -3 examples\03_topsis.py` |
| 04_neural_network | `python3 examples/04_neural_network.py` | `py -3 examples\04_neural_network.py` |
| 05_regression | `python3 examples/05_regression.py` | `py -3 examples\05_regression.py` |
| 06_time_series | `python3 examples/06_time_series.py` | `py -3 examples\06_time_series.py` |
| 07_nn_forecast | `python3 examples/07_nn_forecast.py` | `py -3 examples\07_nn_forecast.py` |
| 08_markov | `python3 examples/08_markov.py` | `py -3 examples\08_markov.py` |
| 09_linear_programming | `python3 examples/09_linear_programming.py` | `py -3 examples\09_linear_programming.py` |
| 10_nonlinear_optimization | `python3 examples/10_nonlinear_optimization.py` | `py -3 examples\10_nonlinear_optimization.py` |
| 11_integer_programming | `python3 examples/11_integer_programming.py` | `py -3 examples\11_integer_programming.py` |
| 12_binary_programming | `python3 examples/12_binary_programming.py` | `py -3 examples\12_binary_programming.py` |
| 13_multiobjective | `python3 examples/13_multiobjective.py` | `py -3 examples\13_multiobjective.py` |
| 14_metaheuristics | `python3 examples/14_metaheuristics.py` | `py -3 examples\14_metaheuristics.py` |
| 15_interpolation | `python3 examples/15_interpolation.py` | `py -3 examples\15_interpolation.py` |
| 16_fitting | `python3 examples/16_fitting.py` | `py -3 examples\16_fitting.py` |
| 17_normalization | `python3 examples/17_normalization.py` | `py -3 examples\17_normalization.py` |
| 18_pca | `python3 examples/18_pca.py` | `py -3 examples\18_pca.py` |
| 19_kmeans | `python3 examples/19_kmeans.py` | `py -3 examples\19_kmeans.py` |
| 20_svm | `python3 examples/20_svm.py` | `py -3 examples\20_svm.py` |
| 21_random_forest | `python3 examples/21_random_forest.py` | `py -3 examples\21_random_forest.py` |
| 22_decision_tree | `python3 examples/22_decision_tree.py` | `py -3 examples\22_decision_tree.py` |
| 23_grey_relation | `python3 examples/23_grey_relation.py` | `py -3 examples\23_grey_relation.py` |
| 24_pearson | `python3 examples/24_pearson.py` | `py -3 examples\24_pearson.py` |
| 25_shortest_path | `python3 examples/25_shortest_path.py` | `py -3 examples\25_shortest_path.py` |
| 26_tsp | `python3 examples/26_tsp.py` | `py -3 examples\26_tsp.py` |
| 27_mst | `python3 examples/27_mst.py` | `py -3 examples\27_mst.py` |
| 28_max_flow | `python3 examples/28_max_flow.py` | `py -3 examples\28_max_flow.py` |
| 29_ode | `python3 examples/29_ode.py` | `py -3 examples\29_ode.py` |
| 30_cellular_automata | `python3 examples/30_cellular_automata.py` | `py -3 examples\30_cellular_automata.py` |
| 31_monte_carlo | `python3 examples/31_monte_carlo.py` | `py -3 examples\31_monte_carlo.py` |

第 09–12 章在未安装 SciPy 时仍会完成顶点枚举或整数枚举等主计算，并打印跳过求解器对照的说明。第 29 章在未安装 SciPy 时 `solve_ivp` 为 not_run，Euler/RK4 仍会执行。

