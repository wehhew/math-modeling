"""先留出最终测试，再在训练部分里验证。测试不参与排序。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, TimeSeriesSplit

from mmsel.errors import UserFacingError
from mmsel.limits import DEFAULT_SEED, DEFAULT_TEST_RATIO


def assert_split_allowed(task: str, split_mode: str, time_column: str | None, group_column: str | None) -> None:
    if task == "time_series" and split_mode != "time":
        raise UserFacingError("时序任务只能按时间切分，禁止随机交叉验证，也禁止用分组打乱代替未来时段。")
    if split_mode == "random" and (time_column or group_column):
        raise UserFacingError("已经指定时间或分组时，禁止随机按行切分。请改用时间切分或分组切分。")
    if split_mode == "time" and not time_column:
        raise UserFacingError("时间切分需要先指定时间列。")
    if split_mode == "group" and not group_column:
        raise UserFacingError("分组切分需要先指定分组列。")
    if task == "time_series" and split_mode == "group":
        raise UserFacingError("时序任务不能改成按组随机划分。那会把以后的观测放进训练。")


def time_holdout(times: pd.Series, test_ratio: float = DEFAULT_TEST_RATIO) -> tuple[np.ndarray, np.ndarray, dict]:
    parsed = pd.to_datetime(times, errors="coerce")
    if parsed.notna().mean() < 0.9:
        numeric = pd.to_numeric(times, errors="coerce")
        if numeric.notna().mean() < 0.9:
            raise UserFacingError("时间列无法稳定解析。请确认它确实是时间或顺序，而不是普通编号。")
        parsed = numeric
    if parsed.isna().any():
        raise UserFacingError("时间列有缺失。补齐或删除这些行之前，不会做时序切分。")
    order = np.argsort(parsed.to_numpy(), kind="mergesort")
    n = len(order)
    if n < 8:
        raise UserFacingError("时间点太少，无法同时留下训练段和最终测试段。")
    n_test = max(1, int(round(n * test_ratio)))
    n_test = min(n_test, max(1, n // 3))
    cut = n - n_test
    values = parsed.to_numpy()[order]
    while cut > 1 and values[cut] == values[cut - 1]:
        cut -= 1
    if cut < max(4, n // 2):
        raise UserFacingError("边界上相同时间戳太多，无法切出互不重叠的训练时段和测试时段。")
    train_idx = order[:cut]
    test_idx = order[cut:]
    train_times = set(pd.Series(values[:cut]).astype(str))
    test_times = set(pd.Series(values[cut:]).astype(str))
    if train_times & test_times:
        raise UserFacingError("时间切分后训练和测试仍有相同时间，已停止。")
    return train_idx, test_idx, {
        "mode": "time",
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "time_overlap": 0,
    }


def group_holdout(groups: pd.Series, test_ratio: float = DEFAULT_TEST_RATIO, seed: int = DEFAULT_SEED) -> tuple[np.ndarray, np.ndarray, dict]:
    labels = groups.astype(str)
    if labels.isna().any() or (labels == "nan").any():
        raise UserFacingError("分组列有缺失，不能做分组切分。")
    unique = np.array(sorted(labels.unique()))
    if len(unique) < 4:
        raise UserFacingError("分组数量少于 4，无法同时保留训练组和测试组。不会改用随机行切分来凑数。")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test = max(1, int(round(len(unique) * test_ratio)))
    n_test = min(n_test, len(unique) - 2)
    test_groups = set(unique[:n_test])
    test_mask = labels.isin(test_groups).to_numpy()
    test_idx = np.flatnonzero(test_mask)
    train_idx = np.flatnonzero(~test_mask)
    overlap = set(labels.iloc[train_idx]) & set(labels.iloc[test_idx])
    if overlap:
        raise UserFacingError("分组切分出现重叠，已停止。")
    return train_idx, test_idx, {
        "mode": "group",
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_test_groups": int(len(test_groups)),
        "group_overlap": 0,
    }


def random_holdout(index: pd.Index, y: pd.Series | None, test_ratio: float, seed: int, stratify: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    del index
    n = len(y) if y is not None else 0
    if y is None:
        raise UserFacingError("随机留出缺少行数。")
    n = int(len(y))
    if n < 8:
        raise UserFacingError("行数太少，无法保留独立测试段。")
    rng = np.random.default_rng(seed)
    positions = np.arange(n)
    if stratify:
        labels = pd.Series(y).astype(str).reset_index(drop=True)
        parts = []
        for label, sub in labels.groupby(labels):
            local = sub.index.to_numpy()
            if len(local) < 2:
                raise UserFacingError(f"类别「{label}」少于 2 行，不能做分层留出。")
            take = max(1, int(round(len(local) * test_ratio)))
            take = min(take, len(local) - 1)
            chosen = rng.choice(local, size=take, replace=False)
            parts.append(chosen)
        test_idx = np.sort(np.concatenate(parts))
        train_idx = np.array([i for i in positions if i not in set(test_idx)])
    else:
        n_test = max(1, int(round(n * test_ratio)))
        n_test = min(n_test, n // 3)
        perm = rng.permutation(n)
        test_idx = np.sort(perm[:n_test])
        train_idx = np.sort(perm[n_test:])
    return train_idx, test_idx, {"mode": "random", "n_train": int(len(train_idx)), "n_test": int(len(test_idx))}


def group_overlap(groups: pd.Series, train_idx: np.ndarray, test_idx: np.ndarray) -> list[str]:
    left = set(groups.iloc[train_idx].astype(str))
    right = set(groups.iloc[test_idx].astype(str))
    return sorted(left & right)


def make_cv_splitter(protocol: str, folds: int, seed: int, y=None, groups=None):
    if protocol == "stratified_cv":
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    if protocol == "kfold":
        return KFold(n_splits=folds, shuffle=True, random_state=seed)
    if protocol == "group_kfold":
        return GroupKFold(n_splits=folds)
    if protocol == "time_series":
        return TimeSeriesSplit(n_splits=folds)
    raise UserFacingError("当前样本不足以做交叉验证，已停止，不会用全量回代分数冒充 CV。")


def iter_splits(splitter, X, y, groups, protocol: str):
    if protocol == "group_kfold":
        yield from splitter.split(X, y, groups)
    else:
        yield from splitter.split(X, y)
