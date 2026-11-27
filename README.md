# 2026 APMCM Problem B — 问题一与第 0 层物理底座集成分支（`model/q1-wlr-we-fbs-v21`）

本分支归档**第 0 层三问共享物理底座（v2.0 A+ 双轨）**、问题一 v2.1 基准及**已完成十炉独立验收的 v2.2**。

## 目录结构
- `src/common/`：**第 0 层统一物理底座**（`preprocess_core.py`）——内置全 10 份官方 `.xlsb`（含修正版附件 1）SHA-256 与 `.npz` 轻指纹防呆校验、主吹/二次补吹断崖切分（`Att05@751`, `Att07@1434`）、A+ 双轨 PAVA 保单调时间重建（严格保证 `dt >= 0.5 s`）、动态双线谷底分割 1 参数 NIST 波长内标校准、零外推跨炉公共网格 `COMMON_WL (343.0–1022.5 nm)` 及拉曼烟气卡死平台掩码。
- `src/q1/`：问题一核心重构引擎（`q1_core_v21.py`）、Phase 1 端到端盲测与 5 方法消融对比（`q1_benchmark_v21.py`）、Phase 2 全 10 炉批量重构与自动化验收（`q1_reconstruct_all_v21.py`）、物理真实性核验与光谱解剖脚本。
- `docs/`：从赛题初步分析、画像核验、问题一/问题二/第 0 层三轮无上下文独立同行评审到终稿方案的完整演进文档（`01_`–`19_`）。
- `results/`：
  - `results/layer0/`：第 0 层 `L0-C1 ~ L0-C5` 5/5 PASS 门禁报告、10 炉标准化物理总表、`Att05` 10 种子×5 折 LOHO 盲测表；
  - `results/q1_v21/`、`results/q1_anatomy/`、`results/verification/`：问题一盲测表、10 炉验收表与诊断图。

## 快速复现命令

问题一 v2.2 的环境安装、数据校验、三步复跑、验收和双口径缓存说明见 [Q1 v2.2 复现指南](docs/reproducibility_q1_v22.md)。下方命令仅执行第 0 层自检。
```bash
# 指定本地原始 .xlsb 目录或已缓存的 .npz 目录（遵循 <50 MB 规范，大文件不入库）
export APMCM_RAW_DIR=/path/to/raw_xlsb
export APMCM_CACHE_DIR=/path/to/cache_npz

# 运行第 0 层物理底座 L0-C1 ~ L0-C5 自检
python -m src.common.preprocess_core --verify
```
