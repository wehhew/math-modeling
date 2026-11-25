"""聚类：固定种子、离群不删、轮廓系数不是分类准确率。"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from mmsel.errors import UserFacingError, public_fail_text
from mmsel.limits import CLUSTER_HIERARCHICAL_MAX_ROWS, DEFAULT_SEED
from mmsel.models import CHAPTER_OF, DISPLAY_NAME, INTERPRETABILITY, estimator_note, interpretability_source


def run_clustering(frame: pd.DataFrame, roles: dict[str, str], spec: dict) -> dict:
    features = [name for name, role in roles.items() if role == "feature"]
    if not features:
        raise UserFacingError("聚类需要你确认至少一列数值特征。工具不会把未确认列或编号拿来算距离。")
    work = frame.reset_index(drop=True)
    matrix = work[features]
    numeric = []
    for name in features:
        if not pd.api.types.is_numeric_dtype(matrix[name]):
            raise UserFacingError(f"聚类特征「{name}」不是数值。请改成数值测度，或不要把类别编号当成距离。")
        numeric.append(name)
    data = matrix[numeric].apply(pd.to_numeric, errors="coerce")
    if len(data) < 6:
        return _pack([], "行数少于 6，不计算轮廓系数，也不给出聚类名次。", spec, numeric)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    filled = imputer.fit_transform(data)
    scaled = scaler.fit_transform(filled)
    if not np.isfinite(scaled).all():
        raise UserFacingError("聚类特征含有无法处理的数值。")
    if np.nanstd(scaled) == 0 or np.allclose(scaled, scaled[:1]):
        failed = _shell("kmeans", "failed", "特征没有变异（常数或完全相同的行），K-means 没有可解释的距离结构。", False)
        failed_db = _shell("dbscan", "failed", "没有变异，密度聚类无法形成有意义的簇。", False)
        return _pack([failed, failed_db], "常数特征不能聚类。", spec, numeric)
    seed = int(spec.get("seed", DEFAULT_SEED))
    candidates = []
    k_user = spec.get("n_clusters")
    try:
        kmeans_result, chosen_k = _kmeans(scaled, seed, k_user)
        candidates.append(kmeans_result)
    except UserFacingError:
        raise
    except Exception as exc:  # noqa: BLE001
        candidates.append(_shell("kmeans", "failed", public_fail_text(exc), False))
        chosen_k = None
    candidates.append(_dbscan(scaled, seed))
    if chosen_k and len(scaled) <= CLUSTER_HIERARCHICAL_MAX_ROWS:
        candidates.append(_hierarchical(scaled, chosen_k, seed))
    else:
        candidates.append(_shell("agglomerative", "not_run", "没有合法的簇数，或行数超过层次聚类的预算上限，未运行。", False))
    note = (
        "轮廓系数不是分类准确率，也不能跨 K-means、DBSCAN 和层次聚类排成一个名次。"
        "单簇或几乎全是噪声时记为失败，不进入名次。预处理拟合于全部纳入聚类的行。"
    )
    return _pack(candidates, note, spec, numeric, seed=seed)


def _kmeans(scaled: np.ndarray, seed: int, k_user) -> tuple[dict, int]:
    n = len(scaled)
    if k_user is None:
        upper = int(min(6, n - 1, max(2, n // 15)))
        ks = list(range(2, max(3, upper + 1)))
    else:
        k_user = int(k_user)
        if k_user < 2 or k_user >= n:
            raise UserFacingError(f"聚类数必须在 2 和 {n - 1} 之间。")
        ks = [k_user]
    started = time.perf_counter()
    trials = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = model.fit_predict(scaled)
        if len(set(labels)) < 2:
            continue
        score = float(silhouette_score(scaled, labels))
        trials.append((score, k, labels, model.inertia_))
    elapsed = time.perf_counter() - started
    if not trials:
        raise UserFacingError("K-means 没有得到至少两个簇。")
    trials.sort(key=lambda item: (-item[0], item[1]))
    score, k, labels, inertia = trials[0]
    stability = _stability(scaled, k, seed, labels)
    shell = _shell(
        "kmeans",
        "ran",
        "多起点 n_init=10。轮廓系数只描述这个算法自己的几何结果，不和其他聚类算法比名次，也不是已验证的最优分群。",
        False,
    )
    shell["primary_metric_mean"] = score
    shell["runtime_sec"] = float(elapsed)
    shell["params"] = {
        "seed": seed,
        "n_init": 10,
        "k": int(k),
        "searched_k": [int(item[1]) for item in trials],
        "inertia": float(inertia),
        "stability_mean_ari": stability,
        "noise_ratio": 0.0,
    }
    shell["risks"] = [
        "轮廓系数不是语义质量。",
        "稳定性 ARI 来自三个种子的标签一致程度，低 ARI 说明簇边界不稳。",
        f"三个种子相对主结果的平均 ARI 为 {stability:.3f}。" if stability is not None else "稳定性未计算。",
    ]
    return shell, int(k)


def _stability(scaled, k, seed, labels) -> float | None:
    scores = []
    for offset in (1, 2):
        other = KMeans(n_clusters=k, n_init=10, random_state=seed + offset).fit_predict(scaled)
        scores.append(float(adjusted_rand_score(labels, other)))
    return float(np.mean(scores)) if scores else None


def _dbscan(scaled: np.ndarray, seed: int) -> dict:
    del seed
    n = len(scaled)
    min_samples = int(min(5, max(3, n // 20)))
    min_samples = min(min_samples, n - 1)
    started = time.perf_counter()
    try:
        from sklearn.neighbors import NearestNeighbors

        neighbors = NearestNeighbors(n_neighbors=min_samples).fit(scaled)
        distances, _ = neighbors.kneighbors(scaled)
        kdist = np.sort(distances[:, -1])
        eps_list = [float(np.quantile(kdist, q)) for q in (0.5, 0.75, 0.9)]
        eps_list = [eps for eps in eps_list if eps > 0]
        best = None
        for eps in eps_list:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(scaled)
            n_clusters = len(set(labels) - {-1})
            noise = float(np.mean(labels == -1))
            if n_clusters < 2 or noise >= 0.5:
                continue
            core = labels != -1
            if core.sum() <= n_clusters:
                continue
            score = float(silhouette_score(scaled[core], labels[core]))
            if best is None or score > best[0]:
                best = (score, eps, labels, noise, n_clusters)
        elapsed = time.perf_counter() - started
        if best is None:
            shell = _shell("dbscan", "failed", "在尝试的 eps 下没有同时满足至少两簇且噪声比例低于 0.5 的结果。失败结果不进入名次。", False)
            shell["runtime_sec"] = float(elapsed)
            shell["params"] = {"min_samples": min_samples, "eps_tried": eps_list}
            return shell
        score, eps, labels, noise, n_clusters = best
        shell = _shell("dbscan", "ran", "eps 从 k 距离分位数里挑选。噪声点只标记不删除。该轮廓系数只在非噪声点上计算，不能和 K-means 比高低。", False)
        shell["primary_metric_mean"] = score
        shell["runtime_sec"] = float(elapsed)
        shell["params"] = {"eps": eps, "min_samples": min_samples, "noise_ratio": noise, "n_clusters": n_clusters}
        shell["risks"] = [f"噪声比例 {noise:.3f}。轮廓系数只在非噪声点上计算，不代表业务分群。"]
        return shell
    except Exception as exc:  # noqa: BLE001
        return _shell("dbscan", "failed", public_fail_text(exc), False)


def _hierarchical(scaled: np.ndarray, k: int, seed: int) -> dict:
    del seed
    started = time.perf_counter()
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(scaled)
    elapsed = time.perf_counter() - started
    if len(set(labels)) < 2:
        return _shell("agglomerative", "failed", "层次聚类没有形成两个簇。", False)
    score = float(silhouette_score(scaled, labels))
    shell = _shell("agglomerative", "ran", "使用与 K-means 相同的 K，只作几何对照。不把轮廓系数当成跨算法名次。", False)
    shell["primary_metric_mean"] = score
    shell["runtime_sec"] = float(elapsed)
    shell["params"] = {"k": int(k), "linkage": "ward"}
    shell["risks"] = ["层次聚类没有用标签计算准确率。"]
    return shell


def _shell(model_id, status, notes, rank_eligible) -> dict:
    return {
        "id": model_id,
        "display_name": DISPLAY_NAME[model_id],
        "chapter_id": CHAPTER_OF[model_id],
        "status": status,
        "origin": "本次实跑" if status == "ran" else ("实跑失败" if status == "failed" else "未运行"),
        "rank_eligible": rank_eligible,
        "primary_metric_name": "silhouette",
        "primary_metric_mean": None,
        "primary_metric_std": None,
        "std_is_confidence_interval": False,
        "direction": "higher_better",
        "runtime_sec": None,
        "interpretability": INTERPRETABILITY[model_id],
        "interpretability_source": interpretability_source(model_id),
        "premises": [estimator_note(model_id)],
        "risks": ["无标签，禁止把轮廓系数写成分类准确率。", notes],
        "notes": notes,
        "test_metric": None,
        "test_used_for_ranking": False,
        "params": {},
    }


def _pack(candidates, note, spec, features, seed=DEFAULT_SEED) -> dict:
    return {
        "task": "clustering",
        "warnings": [note],
        "split": {"mode": "not_applicable", "reason": "无监督聚类不做预测留出，也不把样本当分类测试集。"},
        "protocol": {
            "name": "internal_geometry",
            "rank": any(item["rank_eligible"] for item in candidates),
            "folds": 0,
            "reason": note,
            "std_available": False,
        },
        "candidates": candidates,
        "ranking_uses_test": False,
        "test_checked_ids": [],
        "test_check_count": 0,
        "seed": int(spec.get("seed", seed)),
        "budget_sec": float(spec.get("budget_sec", 20)),
        "features": features,
        "n_rows": None,
        "n_train": None,
        "n_test": 0,
        "target": None,
        "target_kind": None,
        "prepared": {"warnings": [note]},
    }
