# 第 0 层统一物理底座 `src/common/preprocess_core.py` 设计方案与验收标准

> **对应 GitHub 任务**：Issue #8 **需求模块 A（最高优先级，三问共享）**，同时直接解除队友 `@s-z-h1122` 认领任务 **B3** 的前置依赖（官方修正版 `Att01` SHA-256 校验清单 + 标准底座接口）。
> **目标入库路径**：`src/common/preprocess_core.py`（子分支 `data/common-preprocess-core` 切自 `model/q1-wlr-we-fbs-v21`，PR 先指回 `model/q1-wlr-we-fbs-v21`）。
> **工作台镜像开发路径**：`<workspace>/scripts\preprocess_core.py`（严格遵守工作区隔离铁律，不污染 `<repo>` 与只读克隆库）。

---

## 一、设计定位与职责边界（“只立基准、不替下游越俎代庖”）

第 0 层底座的核心原则是：**统一修复跨题共有的底层传感器/导出失真（拼接断崖、漏采丢帧时间压缩、光栅波长零点漂移、数据完整性校验），但绝不提前平滑或篡改原始测量值本身**，确保问题一、问题二、问题三建立在同一套严密自洽的物理坐标 $(t_{\text{phys}}, \lambda_{\text{cal}}, \text{segment\_id})$ 之上：

| 底座做（Layer 0 职责） | 底座不做（留给下游各题算法） |
| :--- | :--- |
| 1. 官方 10 炉原始数据寻址、缓存构建与 **SHA-256 完整性强校验**（防误用旧版全零 `Att01`） | 不修改原始光谱强度数值 `spec_raw`（留给 Q1 `v2.2` 白化低秩重构） |
| 2. **A1 主吹/二次补吹拼接断崖识别与切分**（`Att05@752`, `Att07@1435`） | 不提前平滑 `o2_raw` 的 12 s 拍频阶梯（留给 Q2 积分算子 + Pseudo-Huber TV 微分） |
| 3. **A2 耗氧守恒 + PLC 整数量化脉冲物理时间轴 `t_phys` 重建**（`Att05`、`Att06`） | 不插值改写 `co2_raw / co_raw` 数值，仅输出 `gas_flatline_mask` 标记 >3.0 s 卡死平台 |
| 4. **A3 NIST 原子谱线波长内标校准**（离线单炉 / 在线因果双模式）与**严格零外推公共网格** | 不做跨炉烟气特征工程或时滞对齐（留给 Q2 积分 FOPDT 与 Q3 SG-MoE） |

---

## 二、官方 10 炉权威数据清单与零硬编码寻址契约（满足 B3 复现要求）

### 1. 零本机绝对路径四级寻址机制
严禁在入库代码中出现 `<local_path>` 或 `<local_path>`，按以下优先级自动解析数据目录（全部基于 `pathlib.Path` 与环境变量）：
1. 环境变量显式指定：`APMCM_CACHE_DIR`、`APMCM_RAW_DIR`；
2. 仓库标准相对目录：`<repo_root>/data/cache_npz`、`<repo_root>/data/raw`；
3. 同级工作台约定目录：`<repo_root>/../cache_npz`、`<repo_root>/../原始数据`；
4. 自动构建机制：若仅提供 10 个 `.xlsb` 原文件而无 `.npz` 缓存，自动调用 `python-calamine`（备选 `pyxlsb`）流式解析并写入本地 `cache_npz/`（已列入 `.gitignore`，不入库）。

### 2. 全部 10 份官方 `.xlsb` 校验基准表（含官方修正版附件 1）
直接供队友 `@s-z-h1122` 在 B3 复现文档与校验脚本中核对（若检测到旧版烟气全零的附件 1，加载器立即抛出 `RuntimeError` 提示替换）：

| 附件标签 | 原始文件名 | 炉座组 | 行数 $T$ | 字节大小 (Bytes) | SHA-256 完整校验值 |
| :--- | :--- | :---: | :---: | ---: | :--- |
| `Att01_6B03205` | `Attachment 1. Heat No. 6B03205.xlsb` *(官方修正版)* | `6B` | 1479 | `12,633,846` | `8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c` |
| `Att02_6B03206` | `Attachment 2. Heat No. 6B03206.xlsb` | `6B` | 1311 | `11,426,829` | `6a0558bcf4d02316e805fd566d441a21ff14f8c151d09dffc5a786608cf84c46` |
| `Att03_6B03270` | `Attachment 3. Heat No. 6B03270.xlsb` | `6B` | 1413 | `12,203,551` | `f8e48e3dfa90b6b4031746781913e85cfe07c7ad5c69c049f027163a141b9a54` |
| `Att04_6B03271` | `Attachment 4. Heat No. 6B03271.xlsb` | `6B` | 1420 | `12,282,213` | `ecf62c1c46a0ef94a6151d86f66e7c44b2a6005337c7d84735debcffed7a619a` |
| `Att05_6C02057` | `Attachment 5. Heat No. 6C02057.xlsb` | `6C` | 775 | `6,916,786` | `f8b4e18a408a61bf1fed4303f9554ae1d4aec0a643da076cc1ddffe89a1a5d59` |
| `Att06_6C02058` | `Attachment 6. Heat No. 6C02058.xlsb` | `6C` | 1343 | `11,683,960` | `06da7f31ab390489a3efecd0b9047c4851ebfee12a09e86a284ba59fb178940e` |
| `Att07_6C02059` | `Attachment 7. Heat No. 6C02059.xlsb` | `6C` | 1555 | `13,807,095` | `c86b2a668c62e3089249e4e1b9ffd284351919c2a244c11ef86ed89ed5febba5` |
| `Att08_6C02060` | `Attachment 8. Heat No. 6C02060.xlsb` | `6C` | 1373 | `12,224,247` | `f135704ec92aa9418ae3d8c03b7c31ef4af27976b35fabf8430c5a8cdbfd0072` |
| `Att09_6C02107` | `Attachment 9. Heat No. 6C02107.xlsb` | `6C` | 1459 | `12,944,390` | `30e817ac542c4ca852730c9c39ea72eea39199c7750acdb24fd5d8e9305cfb56` |
| `Att10_6C02108` | `Attachment 10. Heat No. 6C02108.xlsb` | `6C` | 1461 | `13,021,834` | `06d915ba1c186da76b60a110bddf51b9a52944f623ad9e55eef02bc40cd4d90e` |

---

## 三、三大核心模块数学建模与算法细节

### 模块 A1：主吹/补吹拼接断崖检测与切分（`detect_process_segments`）

1. **物理机制与定量判据**：
   转炉主吹结束后停吹倒炉数分钟（烟道残余 $\text{CO}/\text{CO}_2$ 彻底排空归零），再做约 1 分钟低碳二次补吹并被直接拼接在表尾。这与中途采样丢帧（如 `Att05` 最大丢帧 $\Delta V_{\text{O}_2} = +34.02\;\text{m}^3$、`Att06` $\Delta V_{\text{O}_2} = +23.55\;\text{m}^3$，两侧烟气均维持高通量连续演化）有本质区别。
   定义拼接断崖集合：
   $$\mathcal{C} = \Big\{\, i \in \{0,\dots,T-2\} \;\Big|\; V_{\text{O}_2}(i+1) - V_{\text{O}_2}(i) > 15.0\;\text{m}^3 \;\land\; C_{\text{tot}}(i+1) - C_{\text{tot}}(i) < -15.0\;\text{m}^3/\text{s} \,\Big\}$$
   其中 $C_{\text{tot}} = Q_{\text{CO}_2} + Q_{\text{CO}}$。
2. **全 10 炉实测唯一命中结果（零漏报、零误报）**：
   - `Att05_6C02057`：`i = 751`（即 1-based `seq 752 → 753`），$\Delta V_{\text{O}_2} = +54.91\;\text{m}^3$，$C_{\text{tot}}: 43.69 \to 1.14$ → 切分为主吹 `[0:752]`（752 帧）+ 补吹 `[752:775]`（23 帧）；
   - `Att07_6C02059`：`i = 1434`（即 1-based `seq 1435 → 1436`），$\Delta V_{\text{O}_2} = +30.22\;\text{m}^3$，$C_{\text{tot}}: 45.49 \to 0.82$ → 切分为主吹 `[0:1435]`（1435 帧）+ 补吹 `[1435:1555]`（120 帧）；
   - 其余 8 炉：$\mathcal{C} = \varnothing$，全段 `segment_id = 0`。
3. **跨题无泄露说明**：
   该切分用于还原真实的物理冶炼批次边界（主吹批次 vs 停炉数分钟后的补吹批次），问题三在主吹批次可观测域 $[0, T_{\text{pri}}-\tau]$ 内严格执行纯光谱因果预测，推理期绝不读取测试帧烟气真值。

---

### 模块 A2：耗氧守恒 + PLC 整数量化脉冲物理时间轴重建（`reconstruct_physical_time`）

1. **核心物理新发现（0.23% 整数量化残差铁证）**：
   实测全部 10 炉底层氧枪流量计按固定硬件时钟周期 $\tau_{\text{tick}}$ 离散更新，单次脉冲体积量子 $q_1(t) = Q_{\text{set}}(t)\,\tau_{\text{tick}}$（早期 `~2.34 m³`、主吹 `~4.74 m³`、高流档 `~6.00 m³`）。
   - 在 **`Att06_6C02058`** 第 `192 → 194` 索引处，前后紧邻单脉冲精确为 $q_1 = 4.71\;\text{m}^3/\text{s}$，而两步跳变分别为 **`23.55 = 5 × 4.710 m³`** 与 **`14.15 = 3 × 4.717 m³`**——精确对应 **`5.0 s`**（漏采 9 帧）与 **`3.0 s`**（漏采 5 帧）！
   - 在 **`Att05_6C02057`** 主吹段全部 511 个正跳步中，$\Delta V_i / \hat{q}_1(i)$ 偏离最近正整数 $m_i \in \mathbb{Z}_+$ 的**中位残差仅为 `0.0023`（`0.23%`）**！铁证 `Att05` 并非高流率短吹，而是正常约 `715 s` 主吹在采集端经历了 ~47% 全局随机抽帧。
2. **三类炉次分层精确重建算法（零循环论证、消除跨组偏置与倍频歧义）**：
   - **情况 1：8 个无丢帧常规炉次**（`Att01–04, Att07–10`）：
     在各自连续工况段（主吹段、以及 `Att07` 补吹段）内严格保持 $\Delta t = 0.5\;\text{s}$，即 $t_{\text{phys,seg}}[k] = 0.5\,k$。
   - **情况 2：局部离散漏采炉次 `Att06_6C02058`**：
     自动识别段内孤立超限跳步（$\Delta V_i > 10.5\;\text{m}^3$，即 `i = 192, 193`），由两侧对称无丢帧窗口（各 20 个正脉冲）提取局部单脉冲基准 $q_{1,\text{loc}} = 4.71\;\text{m}^3$ 及脉冲周期 $\tau_{\text{tick}}$，恢复精确半秒对齐步长 $\Delta t_{192} = 5.0\;\text{s}$、$\Delta t_{193} = 3.0\;\text{s}$（累计补回 `7.0 s` 缺失时长，全炉主吹真实时长 `678.0 s`）。
   - **情况 3：全局随机抽帧炉次 `Att05_6C02057`（6C 同组慢度锚定 + 同炉 PLC 整数脉冲混合解码）**：
     为同时规避“纯局部流率法因全局抽帧低估 263 s”、“跨组 9 炉中位法引入 17.4 s 偏置”以及“纯盲 GCD 在 `6.0 m³/s` 档位发生 `6.0 = 2×3.0` 二倍频误判”三大陷阱：
     1. **同炉座 6C 慢度先验构建**：仅用其余 5 个同炉座 `6C` 完整主吹段（修复后 `Att06`, `Att07[:1435]`, `Att08`, `Att09`, `Att10`）在耗氧进度网格 $V \in [0, 3500]\;\text{m}^3$ 上计算中位慢度曲线 $s_{\text{6C}}(V) = \text{median}_h\big(dt^{(h)}/dV^{(h)}\big)$ 及四分位离散带，同时标定 `6C` 平均脉冲时钟周期 $\bar{\tau}_{\text{tick,6C}} \approx 0.956\;\text{s}$；
     2. **先验约束下的同炉 PLC 整数脉冲解码**：对 `Att05` 主吹段每个正跳步 $u_k$，以 $q_{\text{prior}}(u_k) = \bar{\tau}_{\text{tick,6C}} / s_{\text{6C}}(V_{u_k})$ 锁定基频搜索邻域 $[0.80\,q_{\text{prior}}, 1.25\,q_{\text{prior}}]$，在局部 13 个正跳步窗口内由截尾最小一乘拟合本炉精确脉冲量子 $\hat{q}_1(u_k)$ 并解码整数脉冲计数 $m_k = \max\big(1, \text{round}(\Delta V_{u_k}/\hat{q}_1(u_k))\big)$；
     3. **无棘轮偏置单调时间合成**：在更新节点上融合本炉脉冲计时与同组慢度积分（$\Delta T_k = \frac{1}{2} m_k \bar{\tau}_{\text{tick,6C}} + \frac{1}{2}\int_{V_{u_{k-1}}}^{V_{u_k}} s_{\text{6C}}(v)\,dv$），在相邻更新节点间的零增量帧（$\Delta V = 0$）上严格均匀单调内插（确保任意相邻帧 $\Delta t_i > 0$，且无单向 `max(0.5, ...)` 累积正偏置！）；`Att05` 23 帧补吹段按同法由其自身 `~2.76 m³/s` 脉冲量子还原段内时间轴；
     4. **留一炉（LOHO）盲测标定不确定度带**：在 5 个完整 `6C` 炉上做 `seed=2026` 的 47% 随机丢帧留一盲测，输出逐点时间不确定度 `t_phys_uncertainty_s`（终点约 `±12 s`）。**全程零接触烟气列**，独立检验恢复后的烟气氧平衡比与 CO 达峰进度。
3. **双时钟字段设计（防跨断崖积分/连线错误）**：
   - `t_phys_seg`：每段独立从 `0.0 s` 起算的连续物理秒数（Q1/Q2 段内导数、积分、滑窗、样条唯一合法时钟）；
   - `t_phys_plot` + `t_gap_before`：供全过程断轴可视化使用，在补吹起点 `T_pri` 标记 `t_gap_before[T_pri] = np.nan`（断轴指示）并平移固定视觉留白（如 `+30 s` 灰带分隔），绝不把停吹期并入流量积分。

---

### 模块 A3：NIST 原子谱线波长内标校准与无外推公共网格（`calibrate_wavelengths_nist`）

1. **全 10 炉亚像素实测硬件真相**：
   以空气中三大碱金属特征发射线为物理绝对标尺：
   $$\lambda_{\text{Na}}^* = 589.294\;\text{nm}, \qquad \lambda_{\text{K1}}^* = 766.490\;\text{nm}, \qquad \lambda_{\text{K2}}^* = 769.896\;\text{nm}$$
   对各炉主吹中后期非饱和光谱 85% 分位包络做局部线性连续谱扣除 + 抛物线亚像素顶点拟合，实测偏差：
   - **`6C` 组全部 6 炉（`Att05–10`）**：`Na` 偏差 `-0.004 ~ +0.145 nm`，`K1` 偏差 `-0.026 ~ +0.102 nm`，`K2` 偏差 `-0.177 ~ -0.084 nm` —— 三线均值系统偏移仅 **`-0.01 nm`**（出厂标定精准，无需大幅改动，微调 `< 0.1 nm` 即可）；
   - **`6B` 组全部 4 炉（`Att01–04`）**：`Na` 偏差 **`-0.718 ~ -0.821 nm`**，`K1` 偏差 **`-0.517 ~ -0.731 nm`**，`K2` 偏差 **`-0.515 ~ -0.654 nm`** —— 同一台 `6B` 光谱仪存在极其稳定的静态线性蓝移（炉间标准差仅 `0.04–0.09 nm`！）。
2. **离线单炉 vs 在线因果双模式配准（杜绝 Q3 时间穿越泄露）**：
   采用受约束一阶仿射标定模型 $\lambda_{\text{cal}} = a_h (\lambda - \lambda_0) + \lambda_0 + b_h$（中心 $\lambda_0 = 680\;\text{nm}$，物理色散微调约束 $|a_h - 1| \le 0.0015$）：
   - **`mode="offline_heat"`（默认用于 Q1 / Q2）**：利用本炉主吹段非饱和活跃帧拟合 $(a_h, b_h)$，使每炉自身三大原子峰对齐 NIST 真值（残差 `< 0.12 nm`）；
   - **`mode="causal_online"`（专供 Q3 实时推理与 LOHO 盲测）**：支持 ① **纯因果在线自标定**（截止当前时刻 $t$，仅统计已观测到的历史非饱和亮帧亚像素峰位在线更新 $\hat{b}_h(t)$，起吹初期未出峰时置 `0` 或先验均值）与 ② **LOHO 折内炉座硬件常数传递**（仅由训练折中的 `6B`/`6C` 样本拟合组级静态硬件参数），**100% 满足实时预测因果律**。
3. **关键边界修正：严格零外推跨炉公共网格 `COMMON_WL`**：
   - **隐患排查**：`6B` 原始最左端波长为 `340.535 nm`，经 `+0.78 nm` NIST 蓝移修正后，真实起始波长右移至 **`~341.31 nm`**！若沿用旧版 `341.0 nm` 起点，`6B` 最左端 `341.0–341.31 nm` 会被迫进入样条外推区！同理 `6C` 最右端为 `1023.30 nm`。
   - **修正定稿**：统一跨炉公共网格定义为
     $$\texttt{COMMON\_WL} = \text{np.linspace}(341.5,\; 1022.5,\; 1363) \quad (\Delta\lambda = 0.50\;\text{nm})$$
     严格落入全部 10 炉校准后波长域 `[341.35, 1023.20] nm` 内部，**100% 纯内插、零边界外推**。

---

### 附加辅助标记：拉曼烟气分析仪卡死假平台掩码（`detect_gas_flatlines`）
- 在不改动 `co2_raw / co_raw` 任何数值的前提下，自动检测活跃吹炼区（$C_{\text{tot}} > 2.0\;\text{m}^3/\text{s}$）连续 `> 6` 帧（即 `> 3.0 s`，远超正常 `1.5 s` 3 帧刷新周期）满足 $\Delta\text{CO}_2 = 0 \land \Delta\text{CO} = 0$ 的冻结区间，将平台内部点（保留首帧更新点）标为 `gas_flatline_mask = True`（精准捕获 `Att04` 23 帧/`11.5 s`、`Att10` 22 帧/`11.0 s`、`Att02` `8.5 s`、`Att09` `7.0 s` 传感器卡死段，供问题二重构平滑自动降权）。

---

## 四、公开 API 与返回数据结构契约

```python
@dataclass(frozen=True)
class HeatPreprocessed:
    tag: str                       # "Att01_6B03205" .. "Att10_6C02108"
    heat_no: str                   # "6B03205" .. "6C02108"
    group: str                     # "6B" | "6C"
    n_rows: int                    # T
    seq: np.ndarray                # (T,) int32, 1-based原始序号
    wl_raw: np.ndarray             # (2047,) float64, 表头原始波长
    wl_cal: np.ndarray             # (2047,) float64, NIST内标校准后波长
    wl_cal_meta: dict              # {"a": float, "b": float, "mode": str, "raw_err_nm": ..., "cal_err_nm": ...}
    spec_raw: np.ndarray           # (T, 2047) float64/float32, 原始光谱计数
    o2_raw: np.ndarray             # (T,) float64, 原始累计耗氧量 (m^3)
    co2_raw: np.ndarray            # (T,) float64, 原始CO2流量 (m^3/s)
    co_raw: np.ndarray             # (T,) float64, 原始CO流量 (m^3/s)
    t_nom: np.ndarray              # (T,) float64, 名义0.5s均匀时间轴
    t_phys_seg: np.ndarray         # (T,) float64, 各段独立从0起算的单调物理时间轴 (s)
    t_phys_plot: np.ndarray        # (T,) float64, 全过程断轴绘图时间轴 (s)
    t_gap_before: np.ndarray       # (T,) float64, 步前缺失时长(补吹断崖处为NaN)
    t_uncertainty_s: np.ndarray    # (T,) float64, 物理时间轴逐点不确定度 (s)
    segment_id: np.ndarray         # (T,) int8, 0=主吹段, 1=二次补吹段
    has_reblow: bool               # Att05/Att07为True, 其余为False
    primary_slice: slice           # slice(0, T_pri)
    reblow_slice: slice | None     # slice(T_pri, T) or None
    frame_drop_mask: np.ndarray    # (T,) bool, 标记发生整行漏采跳变的右端帧
    gas_flatline_mask: np.ndarray  # (T,) bool, 标记>3.0s拉曼分析仪卡死假平台内部帧
```

核心入口函数：
1. `load_all_preprocessed(mode_wl="offline_heat", verify_sha256=True) -> dict[str, HeatPreprocessed]`：一次性加载并完成全 10 炉第 0 层标准化处理（由于 `Att05` 需引用 `6C` 同组先验，内部先解析全部 10 炉基础段与 `Att06` 修补，再合成 `Att05` 时间轴与全 10 炉波长校准，总耗时 `< 1.5 s`）；
2. `load_heat_preprocessed(tag_or_index, ...)`：单炉便捷读取接口；
3. `causal_calibrate_wavelength_online(wl_raw, spec_prefix)`：专供问题三在线流式推理调用的纯因果波长校准函数；
4. `run_layer0_verification(out_dir)`：执行下述 5 项硬门禁自检并导出 `l0_summary_table.csv` 与 `l0_att05_loho_benchmark.csv`。

---

## 五、第 0 层自动化硬验收标准（`L0-C1` ~ `L0-C5`，必须 5/5 全绿）

| 门禁编号 | 检验内容 | 量化 Pass 红线 |
| :---: | :--- | :--- |
| **L0-C1** | 官方数据源与修正版 `Att01` 完整性 | 10 炉文件齐全，无 `NaN/Inf`；若存在 `.xlsb` 则 SHA-256 10/10 精确匹配；`Att01` 烟气有效（`max(CO) > 50`、`max(CO2) > 20`） |
| **L0-C2** | 主吹/补吹断崖切分准确性 | 自动算法精确且唯一切出 `Att05`（`[0:752] \| [752:775]`）与 `Att07`（`[0:1435] \| [1435:1555]`），其余 8 炉及 44 处中途丢帧跳变误切数 = **`0`** |
| **L0-C3** | 物理时间轴单调性与留一盲测精度 | 全 10 炉各段内 `min(diff(t_phys_seg)) > 0`；`Att06` 修补 `192..194` 后局部表观氧流率回归 `[4.4, 5.1] m³/s`；`Att05` 算法在 5 炉 `6C` 47% 随机丢帧 LOHO 盲测中平均 **`RMSE < 10.0 s`**，且独立验证 `Att05` 烟气氧平衡比落入 **`[5.45, 6.55]`** |
| **L0-C4** | NIST 原子谱线校准与零外推网格 | 校准后全 10 炉 Na (`589.294`)、K1 (`766.490`)、K2 (`769.896`) 亚像素峰位残差最大值 **`< 0.20 nm`**；`COMMON_WL` (`341.5–1022.5 nm`) 10/10 严格落入各炉 `[wl_cal[0], wl_cal[-1]]` 内部 |
| **L0-C5** | 仓库工程合规性（`CONTRIBUTING.md`） | 源码静态扫描零本机盘符路径（`[A-Za-z]:\\` 匹配数为 `0`），随机种子固定 `2026`，CLI 自检一键返回退出码 `0` |

---

## 六、实施与分支协作节奏（与队友无缝衔接）

1. **Step 1（本地实现与自检）**：在工作台编写 `<workspace>/scripts\preprocess_core.py`，跑通 `L0-C1 ~ L0-C5` 全绿并生成两份 CSV 验收表；
2. **Step 2（同步升级问题一 `v2.2`）**：基于 `preprocess_core.py` 完成 **B1 + B2**（`q1_core_v22.py` 接入 `t_phys_seg / segment_id / wl_cal / COMMON_WL`，一并修完边缘外推、窄饱和恢复、黑帧过杀与时间 PCHIP 保形）；
3. **Step 3（干净入库移交 B3 队友 `@s-z-h1122`）**：按两阶段 PR 流程从 `model/q1-wlr-we-fbs-v21` 切分支提交 `src/common/preprocess_core.py` 与 `v2.2` 代码及官方文件 SHA-256 校验表，在 Issue #8 通知 `@s-z-h1122` 正式启动 **B3 独立复现与双口径验收**。
