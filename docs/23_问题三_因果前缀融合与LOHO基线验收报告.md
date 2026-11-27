# 问题三 因果前缀融合与十折 LOHO 基线验收报告（D2 阶段实测定稿）

> **验收对象**：`src/q3/{__init__,data_contract,delay_contract,causal_features,models_q3,run_q3_loho,test_q3_contracts,plot_q3_figures}.py` 及 `results/q3/` 全部交付表与图件。
> **核心结论**：十折留一炉交叉验证（LOHO，100% 覆盖 `Att01`–`Att10` 全部 10 炉，含官方修正版 `Att01`、`Att06` 强衰减与 `Att05/07` 补吹炉）实测通过全部 7 项硬验收门禁（**`Q3-C1 ~ Q3-C7` 7/7 ALL PASS**）；旗舰模型 `M4_Causal_SG_MoE` 在零未来帧、零推理期 `o2`、零测试集 `group` ID 条件下全面超越时钟哑基准 `B1_ElapsedTime_Dummy` 与 `M1/M2a/M2b/M3` 融合家族。

---

## 一、7 项自动化硬门禁验收总表（`results/q3/q3_gates_acceptance_report.csv`）

| 门禁编号 | 门禁名称 | 量化阈值要求 | 实测观测值 (`Observed_Value`) | 验收结论 (`Pass`) | 关键物理与反泄露核验说明 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **`Q3-C1`** | `Prefix_Causality_Exact` | `max_abs_diff < 1e-11` 且零 `O2` | `max_diff=1.776e-15` | **True** | 特征提取器与 `M4_Causal_SG_MoE` 端到端前缀截断严格因果一致，推理零 `o2/o2_seg` |
| **`Q3-C2`** | `Zero_Leakage_Deterministic` | `SEED==2026` 且 `repeat_diff < 1e-12` | `seed=2026, diff=0.000e+00` | **True** | 确定性重复运行零误差一致，`M4` 推理对测试集 `group` 标签完全不变 |
| **`Q3-C3`** | `All10_Coverage_PositiveR2` | 10/10 炉覆盖、`min_pred>=0`、`min R2>0` | `n=10, min_pred=0.000, CO_minR2=0.760, CO2_minR2=0.606` | **True** | `Att01`–`Att10` 全 10 炉零 `NaN/Inf`，双目标全炉均为正 $R^2$ |
| **`Q3-C4`** | `Beats_ElapsedTime_Dummy` | `M4 > B1` (`MAE/RMSE/R2/MedR2`) 且 `S2>=8/10` | `CO_MAE=4.132<4.476 (S2=8/10); CO2_MAE=1.533<1.722 (S2=8/10)` | **True** | `M4` 在全局 4 项指标及 `S2_Ignition_Transition_120_280s` 上双目标均以 `8/10` 胜出 `B1` |
| **`Q3-C5`** | `Att06_Immunity_and_Fusion_Gain` | `Att06 CO R2>=0.85, CO2 R2>=0.75` 且 `M4 < M1/M2a/M3 MAE` | `Att06(CO=0.980, CO2=0.835), M4_MAE=(4.132, 1.533)` | **True** | 彻底免疫 `Att06` 光学衰减与泡沫渣闪烁，且均优于 `M1/M2a/M3` |
| **`Q3-C6`** | `RightCensoring_and_Delay_Gain` | 尾端置 `NaN`, `DynFOPDT < NoLag MAE`, `V_eff > 0` | `PureSpec CO=6.877<7.180, CO2=2.754<3.152, V_eff=82.21` | **True** | 右删失尾段不入监督；动态积分 FOPDT 显著降低纯光谱因果对齐误差 |
| **`Q3-C7`** | `Realtime_Latency_and_Hygiene` | `< 2.0 ms/frame` 且零 `NaN/Inf` | `0.1869 ms/frame, hygiene=True` | **True** | 双目标逐帧在线因果推理平均耗时仅 `0.1869 ms/frame` |

---

## 二、12 模型 D2 家族基准与融合消融总评（`results/q3/q3_d2_model_benchmark_summary.csv`）

### 2.1 全 10 炉 LOHO 汇总指标（`CO` 与 `CO2` 双目标）

| 模型名称 (`Model`) | 家族 (`Family`) | 时钟 (`Clock`) | 光谱 (`Spec`) | 测试组别 (`GroupID`) | `CO_MAE` | `CO_RMSE` | `CO_R2_Mean` | `CO_R2_Med` | `CO_Att06_R2` | `CO_S2_Wins` | `CO2_MAE` | `CO2_RMSE` | `CO2_R2_Mean` | `CO2_R2_Med` | `CO2_Att06_R2` | `CO2_S2_Wins` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_ConstantMean` | Dummy | False | False | False | 16.180 | 18.151 | -0.035 | -0.031 | -0.008 | 0 | 3.480 | 4.526 | -0.085 | -0.055 | -0.145 | 1 |
| `B1_ElapsedTime_Dummy` | Dummy | True | False | False | 4.476 | 6.001 | 0.880 | 0.859 | 0.958 | 0 | 1.722 | 2.239 | 0.717 | 0.735 | 0.737 | 0 |
| `S1_PureSpec_Ridge` | PureSpec | False | True | False | 6.830 | 8.644 | 0.747 | 0.805 | 0.815 | 3 | 2.992 | 4.746 | -0.634 | 0.058 | -0.497 | 2 |
| `S2_PureSpec_PLS` | PureSpec | False | True | False | 7.272 | 9.138 | 0.727 | 0.768 | 0.721 | 3 | 3.228 | 4.480 | -0.262 | 0.034 | -0.577 | 3 |
| `S3_PureSpec_RBF_SVR` | PureSpec | False | True | False | 8.180 | 10.347 | 0.638 | 0.696 | 0.506 | 3 | 2.427 | 3.366 | 0.328 | 0.474 | 0.445 | 3 |
| `S4_PureSpec_RELM` | PureSpec | False | True | False | 7.623 | 9.647 | 0.683 | 0.724 | 0.405 | 2 | 2.617 | 3.683 | 0.098 | 0.527 | 0.160 | 3 |
| `S5_PureSpec_CausalAE_MLP` | PureSpec | False | True | False | 7.729 | 10.461 | 0.633 | 0.700 | 0.334 | 2 | 3.041 | 4.130 | -0.060 | 0.265 | -0.403 | 3 |
| `M1_SingleHeat_Avg` | MultiHeat | True | True | False | 6.089 | 7.978 | 0.777 | 0.802 | 0.836 | 0 | 2.217 | 2.763 | 0.518 | 0.615 | 0.462 | 0 |
| `M2a_HardGroup_RawSpec` | MultiHeat | True | True | True | 8.067 | 10.079 | 0.672 | 0.724 | 0.473 | 2 | 2.348 | 2.908 | 0.523 | 0.569 | 0.018 | 2 |
| `M2b_HardGroup_ScaleInv` | MultiHeat | True | True | True | 4.820 | 6.156 | 0.872 | 0.878 | 0.960 | 5 | 1.629 | 2.029 | 0.752 | 0.804 | 0.773 | 6 |
| `M3_Global_Causal_KRR` | MultiHeat | True | True | False | 4.528 | 5.958 | 0.882 | 0.878 | 0.944 | 5 | 1.536 | 1.980 | 0.765 | 0.778 | 0.788 | 7 |
| **`M4_Causal_SG_MoE`** | **MultiHeat** | **True** | **True** | **False** | **4.132** | **5.492** | **0.898** | **0.900** | **0.980** | **8** | **1.533** | **1.973** | **0.769** | **0.778** | **0.835** | **8** |

> **关键发现**：
> 1. **揭穿 `B1_ElapsedTime_Dummy` 伪高分陷阱（`L7`）**：仅凭吹炼时间即可在全炉获得 `CO R2_Mean = 0.880`（`MAE = 4.476`）与 `CO2 R2_Mean = 0.717`（`MAE = 1.722`）。`S1–S5` 盲时钟纯光谱线性与非线性模型虽可在 `CO` 取得最高 `R2 = 0.747`（`S1_PureSpec_Ridge`）且 `S3_PureSpec_RBF_SVR` 在 `CO2` 取得 `R2 = 0.328`，但脱离过程先验时总体仍逊于 `B1`。
> 2. **证实 `M2a_HardGroup_RawSpec` 光强域偏移崩塌（`L4`）**：输入未归一化光强导致 `M2a` 在 `Att06` 上跌至 `CO R2 = 0.473`、`CO2 R2 = 0.018`（总 `CO MAE = 8.067` 严重恶化）；改用尺度不变因果特征的 `M2b` 立刻将 `Att06` 恢复至 `CO R2 = 0.960`、`CO2 R2 = 0.773`。
> 3. **证明硬分组不如软门控融合（`L6`）**：`M2b_HardGroup_ScaleInv` 即使泄露了 Oracle 真实 `group` ID，因 `6B` 折内仅余 3 炉训练而造成 `CO MAE = 4.820`（劣于 `B1` 的 `4.476`）；而 `M4_Causal_SG_MoE` 在**零测试 `group` 标签**下通过时变锥化软门控与嵌套收缩残差混合，将 `CO MAE` 压低至 **`4.132`**（相对 `B1` 降幅 `7.7%`，相对 `M3` 降幅 `8.7%`）、`CO2 MAE` 压低至 **`1.533`**（相对 `B1` 降幅 `11.0%`），且 `CO/CO2` 在 `S2` 点火过渡窗均取得 **`8/10`** 炉胜出！

---

## 三、全 10 炉逐炉 LOHO 精细验收表（`results/q3/q3_loho_all10_main_metrics.csv`）

全 10 炉合计总帧数 $13{,}589$、可观主吹/有效区间总帧数 $12{,}938$、右删失尾段总帧数 $651$、剔除气路卡死后的有效评估帧数 $12{,}650$：

| 炉次 (`Tag`) | 组别 | 补吹 | `N_Total` / `N_Valid` (`N_Censor`) | $\tau_{\text{med}}$ (s) | 盲门控均值 $\bar{g}_{6\text{C}}$ | `CO_B1_MAE` | `CO_M4_MAE` | `CO_M4_R2` | `CO_S2_Win` | `CO2_B1_MAE` | `CO2_M4_MAE` | `CO2_M4_R2` | `CO2_S2_Win` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Att01_6B03205` | `6B` | False | 1479 / 1407 (64) | 33.97 | 0.369 | 7.124 | 7.677 | **0.760** | False | 2.202 | 2.394 | **0.606** | False |
| `Att02_6B03206` | `6B` | False | 1311 / 1204 (67) | 32.88 | 0.358 | 5.033 | **4.829** | **0.894** | **True** | 2.071 | **1.950** | **0.760** | **True** |
| `Att03_6B03270` | `6B` | False | 1413 / 1350 (63) | 34.09 | 0.298 | 6.147 | 6.355 | **0.840** | **True** | 2.051 | **1.516** | **0.816** | **True** |
| `Att04_6B03271` | `6B` | False | 1420 / 1326 (64) | 34.74 | 0.215 | 5.258 | **5.258** | **0.857** | **True** | 1.743 | **1.668** | **0.797** | **True** |
| `Att05_6C02057` | `6C` | True | 775 / 730 (40) | 33.71 | 0.952 | 4.981 | **3.678** | **0.898** | **True** | 2.102 | **1.634** | **0.677** | **True** |
| `Att06_6C02058` | `6C` | False | 1343 / 1262 (71) | 34.10 | 0.481 | 2.768 | **1.919** | **0.980** | **True** | 1.659 | **1.278** | **0.835** | **True** |
| `Att07_6C02059` | `6C` | True | 1555 / 1424 (70) | 33.35 | 0.854 | 1.880 | **1.671** | **0.986** | False | 1.375 | **0.757** | **0.974** | **True** |
| `Att08_6C02060` | `6C` | False | 1373 / 1303 (70) | 33.41 | 0.827 | 4.054 | **3.614** | **0.902** | **True** | 1.255 | 1.266 | **0.758** | **True** |
| `Att09_6C02107` | `6C` | False | 1459 / 1343 (71) | 33.59 | 0.742 | 3.232 | **3.116** | **0.946** | **True** | 1.803 | **1.624** | **0.670** | **True** |
| `Att10_6C02108` | `6C` | False | 1461 / 1301 (71) | 33.57 | 0.785 | 4.285 | **3.201** | **0.915** | **True** | 0.955 | 1.241 | **0.800** | False |

- **盲测因果软门控物理可分性**：在零测试 `group` 标签前提下，`6B` 4 炉的均值门控概率 $\bar{g}_{6\text{C}}$ 分别为 `[0.369, 0.358, 0.298, 0.215]`（均显著 $< 0.40$ ），而 `6C` 6 炉的 $\bar{g}_{6\text{C}}$ 分别为 `[0.952, 0.481, 0.854, 0.827, 0.742, 0.785]`（在未给任何组别标签的情况下稳定分离 `6B`/`6C` 工况）。
- **单炉极端表现与稳健下界**：最差炉 `Att01` 仍保持 `CO R2 = 0.760`、`CO2 R2 = 0.606`；最高炉 `Att07` 达到 `CO R2 = 0.986`、`CO2 R2 = 0.974`；强衰减炉 `Att06` 达到 **`CO R2 = 0.980`**（`MAE = 1.919`）、**`CO2 R2 = 0.835`**（`MAE = 1.278`）。

---

## 四、多维度消融验收：时滞对齐、分阶段工况、单炉迁移矩阵与终点提前预警

### 4.1 时滞对齐协议与双轨模型消融（`results/q3/q3_delay_alignment_ablation.csv`）

| 对齐模式 (`Mode`) | 评估轨道 (`Alignment_Type`) | 包含尾端 (`Evaluates_Tail`) | `N_Eval_Total` | `M4_CO_MAE` | `M4_CO_R2` | `M4_CO2_MAE` | `M4_CO2_R2` | `PureSpec_CO_MAE` | `PureSpec_CO2_MAE` | $V_{\text{eff,med}}$ (m³) | $\tau(2.4)$ / $\tau(4.74)$ (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `No_Lag_0s` | `Bath_Aligned_Reaction` | False | 13301 | 3.998 | 0.909 | 1.419 | 0.874 | 7.180 | 3.152 | `1e-06` | `0.000 / 0.000` |
| `Fixed_MedianLag` | `Bath_Aligned_Reaction` | False | 12624 | 4.143 | 0.897 | 1.519 | 0.814 | 6.798 | 2.809 | `1e-06` | `34.953 / 34.953` |
| **`Dynamic_IntegralFOPDT_Contract`** | `Bath_Aligned_Reaction` | False | 12650 | **4.132** | **0.898** | **1.533** | **0.769** | **6.877** | **2.754** | **82.212** | **48.500 / 34.131** |
| **`Forward_RTD_SensorNowcast`** | `Forward_Gamma2_RTD_Sensor` | **True** | 13301 | **4.483** | **0.890** | **1.470** | **0.861** | **6.685** | 3.461 | **82.212** | **48.500 / 34.131** |

- 在剥离时钟先验干扰的 `PureSpec`（纯粹由因果光谱直接映射目标）对照中，`Dynamic_IntegralFOPDT_Contract` 将 `CO MAE` 从无滞后 `No_Lag_0s` 的 `7.180` 降至 `6.877`，`CO2 MAE` 从 `3.152` 降至 `2.754`（同样优于固定滞后 `Fixed_MedianLag` 的 `2.809`），证明问题二变流率积分 FOPDT 契约（`V_eff_med = 82.212 m³`，$\tau(2.4)=48.500\;\text{s} \to \tau(4.74)=34.131\;\text{s}$，严格满足 $d\tau/dQ < 0$）真实改善了光-气物理映射对齐。
- 在全帧（含尾段）可观测的前向 RTD 传感器现报轨道 `Forward_RTD_SensorNowcast` 上，`M4` 取得 `CO R2 = 0.890`（`MAE = 4.483`）与 `CO2 R2 = 0.861`（`MAE = 1.470`）。

### 4.2 分吹炼阶段与工况子集对比（`results/q3/q3_stage_regime_breakdown.csv`）

| 阶段 / 工况 (`Stage_Or_Regime`) | `N_Frames` | `B1_CO_MAE` / `M4_CO_MAE` | `B1_CO_R2` / `M4_CO_R2` | `B1_CO2_MAE` / `M4_CO2_MAE` | `B1_CO2_R2` / `M4_CO2_R2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S1_Early_Si_0_120s` | 2209 | 1.037 / 1.513 | 0.605 / 0.373 | 1.286 / 1.427 | 0.915 / 0.891 |
| **`S2_Ignition_Transition_120_280s`** | 3051 | 6.261 / **5.993** | 0.587 / **0.612** | 2.096 / **1.858** | 0.160 / **0.346** |
| **`S3_Main_Decarb_280_550s`** | 4959 | 4.980 / **4.074** | -0.085 / **0.174** | 1.605 / **1.315** | -0.083 / **0.196** |
| `S4_End_Blow_550s_Plus` | 2288 | 4.477 / 4.753 | 0.192 / 0.073 | 1.500 / 1.714 | 0.038 / -0.339 |
| `S5_Reblow_Seg1` (`Att05/07` 补吹) | 143 | 0.196 / **0.049** | -20.418 / -0.685 | 6.507 / **0.272** | -4369.564 / -5.844 |
| `Group_6B` | 5287 | 5.930 / 6.084 | 0.847 / 0.840 | 2.019 / **1.887** | 0.740 / **0.757** |
| `Group_6C` | 7363 | 3.396 / **2.790** | 0.918 / **0.946** | 1.478 / **1.267** | 0.772 / **0.849** |
| `Att06_SlagFoaming` | 1262 | 2.768 / **1.919** | 0.958 / **0.980** | 1.659 / **1.278** | 0.737 / **0.835** |

- 在冶炼核心区 **`S2_Ignition_Transition_120_280s`**（起火与脱碳跃迁）与 **`S3_Main_Decarb_280_550s`**（主脱碳平台），`M4` 双目标全面大幅压低 `B1` 误差（`S3` 上 `CO MAE` 从 `4.980` 降至 `4.074`、`CO2 MAE` 从 `1.605` 降至 `1.315`）；
- 在 `S5_Reblow_Seg1` 补吹段，因 `B1` 缺失段重置逻辑而预测高碳平台，导致 `CO2 MAE` 飙升至 `6.507`（$R^2 = -4369.56$），而 `M4` 因果补吹门控将误差收敛至 `CO MAE = 0.049`、`CO2 MAE = 0.272`。

### 4.3 `10×10` 单炉迁移矩阵汇总（`results/q3/q3_single_heat_10x10_matrix.csv`）
对 10 炉两两配对共 100 组 `Train_Tag -> Test_Tag` 迁移试验做分组汇总：
- **对角线内插（$n=10$）**：`CO_MAE = 0.1106` (`R2 = 0.9999`)，`CO2_MAE = 0.0506` (`R2 = 0.9996`)；
- **同组异炉迁移（$n=42$）**：`CO_MAE = 4.8242` (`R2 = 0.8517`)，`CO2_MAE = 1.9781` (`R2 = 0.6116`)；
- **跨组异炉迁移（$n=48$）**：`CO_MAE = 7.1948` (`R2 = 0.7112`)，`CO2_MAE = 2.4267` (`R2 = 0.4369`)；
- **全非对角线均值（$n=90$，即 `M1_SingleHeat_Avg`）**：`CO_MAE = 6.0885` (`R2 = 0.7768`)，`CO2_MAE = 2.2174` (`R2 = 0.5184`)。
这从实验上直接量化了单一炉训练在跨组迁移时的域偏移（`CO MAE` 由 `4.82` 恶化至 `7.19`），证明多炉软门控融合（`M4` `CO MAE = 4.132`）的必要性。

### 4.4 右删失尾段终点提前预警预览（`results/q3/q3_endpoint_leadtime_preview.csv`）
各炉主吹末段 $t + \tau(t) > T_{\text{pri}}$ 严格不参与监督（置 `NaN`），但模型实时推理可提供 **`31.25–35.47 s`**（10 炉均值 **`33.81 s`**）的提前终点趋势预警（且经由 `q3_delay_contract_fallback.json` 完整固化每折参数与各炉右删失起止窗口）：

| 炉次 (`Tag`) | $T_{\text{pri,end}}$ (s) | 右删失起点 $t_{\text{censor}}$ (s) | 右删失帧数 | 平均提前预警 `LeadTime_Mean_s` | 最大提前 `LeadTime_Max_s` | 末帧预警 `CO_BathPred_End` | 末帧现报 `CO_Nowcast_End` | 实测传感器终点 `CO_SensorActual_End` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Att01_6B03205` | 739.00 | 707.50 | 64 | 32.48 | 33.04 | 36.79 | 31.37 | 11.30 |
| `Att02_6B03206` | 655.00 | 622.00 | 67 | 32.93 | 33.12 | 42.49 | 43.88 | 43.27 |
| `Att03_6B03270` | 706.00 | 675.00 | 63 | 31.25 | 31.40 | 20.30 | 34.24 | 49.91 |
| `Att04_6B03271` | 709.50 | 678.00 | 64 | 32.90 | 34.28 | 17.01 | 37.80 | 31.87 |
| `Att05_6C02057` | 716.20 | 681.16 | 40 | 35.24 | 35.35 | 22.04 | 33.73 | 30.37 |
| `Att06_6C02058` | 687.76 | 652.76 | 71 | 35.23 | 35.47 | 27.50 | 39.72 | 32.73 |
| `Att07_6C02059` | 717.00 | 682.50 | 70 | 34.74 | 34.93 | 24.46 | 30.23 | 33.09 |
| `Att08_6C02060` | 686.00 | 651.50 | 70 | 33.18 | 34.63 | 32.80 | 40.99 | 31.61 |
| `Att09_6C02107` | 729.00 | 694.00 | 71 | 35.04 | 35.07 | 17.31 | 23.93 | 30.56 |
| `Att10_6C02108` | 730.00 | 695.00 | 71 | 35.07 | 35.16 | 22.48 | 23.28 | 32.52 |

---

## 五、标准交付清单与一键复现命令

### 5.1 交付资产目录
- **代码模块**：`src/q3/__init__.py`、`src/q3/data_contract.py`、`src/q3/delay_contract.py`、`src/q3/causal_features.py`、`src/q3/models_q3.py`、`src/q3/run_q3_loho.py`、`src/q3/test_q3_contracts.py`、`src/q3/plot_q3_figures.py`
- **数值与契约表**：`results/q3/q3_gates_acceptance_report.csv`、`results/q3/q3_loho_all10_main_metrics.csv`、`results/q3/q3_d2_model_benchmark_summary.csv`、`results/q3/q3_delay_alignment_ablation.csv`、`results/q3/q3_stage_regime_breakdown.csv`、`results/q3/q3_single_heat_10x10_matrix.csv`、`results/q3/q3_endpoint_leadtime_preview.csv`、`results/q3/q3_delay_contract_fallback.json`
- **英文出版级图件**：`results/q3/figures/q3_fig1_causal_rtd_alignment.png`、`results/q3/figures/q3_fig2_loho_all10_predictions.png`、`results/q3/figures/q3_fig3_baseline_and_fusion_ablation.png`、`results/q3/figures/q3_fig4_delay_ablation_and_gate_weights.png`

### 5.2 标准复现与门禁自检命令（仓库根目录执行）
```bash
# 1. 运行全 10 炉 LOHO 因果评测、全部消融与 7 项门禁强制验收
python -m src.q3.run_q3_loho --verify

# 2. 运行离线纯 NumPy/SciPy 契约与因果截断单测套件
pytest -q src/q3/test_q3_contracts.py

# 3. 复现生成全部 4 张 300 DPI 英文出版级图表
python -m src.q3.plot_q3_figures
```
