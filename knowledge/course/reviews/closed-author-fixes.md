# 四项作者整改：已关闭

核验时间：2026-11-25 08:59 CST（America/Chicago，UTC-6）。审核方只读核验，未覆盖作者章节。

## 21_random_forest（正文措辞）

- 已删除误粘贴的「SVM 解析例不消耗随机数」。
- 现写明：使用 `np.random.default_rng(2026)` 生成合成训练/测试数据，并以 `rng.integers` 做 bootstrap 与节点特征随机选择，会消耗随机数。
- `chapters/21_random_forest.md` SHA-256：`548a8943c22a5fe8ccdf9a9ab68e41e89c4a242117a758a6ae940e3c6898b13c`（与回执一致）。
- 脚本与 evidence 未改。evidence SHA-256 仍为 `0f46d2c30cb49905f7b7d5dd8973dc692d6bc9e52177c8b4ad8db81b315fe77c`。

## 31_monte_carlo（正文措辞）

- 已删除误粘贴的「元胞例不消费随机数」。
- 现写明：使用 `np.random.default_rng(2026)`，`rng.random(10000)` 抽样，再取同一批样本的前 100、1000、10000 个估计积分，会消耗随机数。
- `chapters/31_monte_carlo.md` SHA-256：`3cb7c31c893e81415050aced7bf3692a2bdbb2a906f14ee79da7ffc71afd82f1`（与回执一致）。
- 脚本与 evidence 未改。evidence SHA-256 仍为 `a94970d6df1b3628a194dfe8ad10707f14ea5b3a7fef7ac26be75ff472b1765e`。
- N=1000 区间未覆盖真值、单次误差非单调等表述保留。

## 03_topsis（来源）

- 本轮核心依据改为可访问的 Roszkowska 综述 PDF：`https://mcdm.ue.katowice.pl/files/papers/mcdm11%286%29_11.pdf`。
- digimat.in 的 NPTEL 镜像保留为「历史查阅记录，非本轮可用的必需依据」，并写明本轮未重新请求、不以历史成功标为本轮可读。
- `chapters/03_topsis.md` SHA-256：`42e76f5506fe1a8cac364792071c6a9df9b347da5adf9472948a123aca334201`。
- `evidence/03_topsis.json` SHA-256：`53132cbd5384bbf9884341905ae95c42b9a992c31cad03353afef8ac7a6c3651`（作者同步了证据中的来源说明）。
- `examples/03_topsis.py` SHA-256：`b117d21ee667d31974016538ad3ab91be3dabe00f92f6014432bc137b0bfe804`。终审复跑数值仍与 expected_outputs 一致。

## 14_metaheuristics（来源）

- Luke 落地页改为 https，并保留 https PDF。正文不再使用 `http://people.cs.gmu.edu/...`。
- 回执与本轮核验：https 落地页与 PDF 均可访问，PDF 头为 `%PDF-1.7`；http 落地页为 500。
- `chapters/14_metaheuristics.md` SHA-256：`cf4dd0493a2967e03636c55089d48f2ed8646d9acb7f77f43485c2cf43b3901b`。
- `evidence/14_metaheuristics.json` SHA-256：`5ecc074660baeb43a60cd4d12697cb953cdfd83c6e0aacada34dbfbddd43a935`。
- `examples/14_metaheuristics.py` 未改，SHA-256：`249713df16308722412aaa61955891cddb7de7337f5751ce85391525e59eff44`。终审复跑 SA/GA/PSO 数值与原先一致。
