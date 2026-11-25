"""预算内的小型模型。参数写进记录，不把默认值说成调参后的最优。"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from mmsel.limits import FOREST_TREES, TREE_MAX_DEPTH

INTERPRETABILITY = {
    "dummy_mean": 5,
    "linear": 5,
    "ridge": 5,
    "tree_reg": 4,
    "forest_reg": 3,
    "svr": 2,
    "mlp_reg": 1,
    "dummy_clf": 5,
    "logistic": 4,
    "linear_svm": 2,
    "tree_clf": 4,
    "forest_clf": 3,
    "mlp_clf": 1,
    "naive": 5,
    "seasonal_naive": 4,
    "lag_ridge": 4,
    "lag_tree": 4,
    "mlp_forecast": 1,
    "kmeans": 3,
    "dbscan": 2,
    "agglomerative": 3,
    "topsis": 4,
    "weighted_sum": 5,
    "ahp": 3,
    "fuzzy": 3,
    "lp": 5,
    "milp": 4,
    "binary": 4,
}

DISPLAY_NAME = {
    "dummy_mean": "均值基线",
    "linear": "线性回归",
    "ridge": "岭回归",
    "tree_reg": "回归树",
    "forest_reg": "随机森林回归",
    "svr": "线性支持向量回归",
    "mlp_reg": "小型多层感知机回归",
    "dummy_clf": "多数类基线",
    "logistic": "逻辑回归",
    "linear_svm": "线性支持向量机",
    "tree_clf": "分类树",
    "forest_clf": "随机森林分类",
    "mlp_clf": "小型多层感知机分类",
    "naive": "朴素一步基线",
    "seasonal_naive": "季节条件基线",
    "lag_ridge": "滞后岭回归",
    "lag_tree": "滞后回归树",
    "mlp_forecast": "滞后小型神经网络",
    "kmeans": "K-means（多起点）",
    "dbscan": "DBSCAN",
    "agglomerative": "层次聚类",
    "topsis": "TOPSIS",
    "weighted_sum": "显式权重加权和",
    "ahp": "层次分析法",
    "fuzzy": "模糊综合评价",
    "lp": "线性规划",
    "milp": "整数规划",
    "binary": "0-1 规划",
}

CHAPTER_OF = {
    "dummy_mean": "05_regression",
    "linear": "05_regression",
    "ridge": "05_regression",
    "tree_reg": "22_decision_tree",
    "forest_reg": "21_random_forest",
    "svr": "20_svm",
    "mlp_reg": "04_neural_network",
    "dummy_clf": "20_svm",
    "logistic": "05_regression",
    "linear_svm": "20_svm",
    "tree_clf": "22_decision_tree",
    "forest_clf": "21_random_forest",
    "mlp_clf": "04_neural_network",
    "naive": "06_time_series",
    "seasonal_naive": "06_time_series",
    "lag_ridge": "06_time_series",
    "lag_tree": "06_time_series",
    "mlp_forecast": "07_nn_forecast",
    "kmeans": "19_kmeans",
    "dbscan": "19_kmeans",
    "agglomerative": "19_kmeans",
    "topsis": "03_topsis",
    "weighted_sum": "03_topsis",
    "ahp": "01_ahp",
    "fuzzy": "02_fuzzy",
    "lp": "09_linear_programming",
    "milp": "11_integer_programming",
    "binary": "12_binary_programming",
}

EXACT_LECTURE = {
    "linear": True,
    "tree_reg": True,
    "forest_reg": True,
    "svr": True,
    "mlp_reg": True,
    "linear_svm": True,
    "tree_clf": True,
    "forest_clf": True,
    "mlp_clf": True,
    "naive": True,
    "seasonal_naive": True,
    "lag_ridge": True,
    "mlp_forecast": True,
    "kmeans": True,
    "topsis": True,
    "ahp": True,
    "fuzzy": True,
    "lp": True,
    "milp": True,
    "binary": True,
}


def interpretability_source(model_id: str) -> str:
    return (
        f"定性等级 {INTERPRETABILITY[model_id]}/5，来自方法形式（线性、树、集成、核、网络或规则），"
        "不是一次可解释性实验的测量值。"
    )


def column_kinds(frame) -> tuple[list[str], list[str]]:
    numeric, categorical = [], []
    for name in frame.columns:
        series = frame[name]
        if pd_numeric(series):
            numeric.append(str(name))
        else:
            categorical.append(str(name))
    return numeric, categorical


def pd_numeric(series) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series))


def make_preprocessor(frame) -> ColumnTransformer:
    numeric, categorical = column_kinds(frame)
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    if not transformers:
        raise ValueError("no columns")
    return ColumnTransformer(transformers, remainder="drop")


def make_estimator(model_id: str, seed: int):
    if model_id == "dummy_mean":
        model = DummyRegressor(strategy="mean")
    elif model_id == "linear":
        model = LinearRegression()
    elif model_id == "ridge":
        model = Ridge(alpha=1.0, random_state=seed)
    elif model_id == "tree_reg":
        model = DecisionTreeRegressor(max_depth=TREE_MAX_DEPTH, min_samples_leaf=2, random_state=seed)
    elif model_id == "forest_reg":
        model = RandomForestRegressor(
            n_estimators=FOREST_TREES,
            max_depth=6,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        )
    elif model_id == "svr":
        model = SVR(kernel="linear", C=1.0, max_iter=400)
    elif model_id == "mlp_reg":
        model = MLPRegressor(hidden_layer_sizes=(8,), max_iter=80, random_state=seed, learning_rate_init=0.01)
    elif model_id == "dummy_clf":
        model = DummyClassifier(strategy="most_frequent")
    elif model_id == "logistic":
        model = LogisticRegression(max_iter=250, random_state=seed)
    elif model_id == "linear_svm":
        model = LinearSVC(C=1.0, dual=False, max_iter=800, random_state=seed)
    elif model_id == "tree_clf":
        model = DecisionTreeClassifier(max_depth=TREE_MAX_DEPTH, min_samples_leaf=2, random_state=seed)
    elif model_id == "forest_clf":
        model = RandomForestClassifier(
            n_estimators=FOREST_TREES,
            max_depth=6,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        )
    elif model_id == "mlp_clf":
        model = MLPClassifier(hidden_layer_sizes=(8,), max_iter=80, random_state=seed, learning_rate_init=0.01)
    else:
        raise KeyError(model_id)
    return model


def make_pipeline(frame, model_id: str, seed: int) -> Pipeline:
    return Pipeline([("pre", make_preprocessor(frame)), ("model", make_estimator(model_id, seed))])


def estimator_note(model_id: str) -> str:
    exact = EXACT_LECTURE.get(model_id, False)
    chapter = CHAPTER_OF[model_id]
    if exact:
        return f"可执行方法，对应讲义 {chapter}。默认参数受预算限制，不是网格搜索冠军。"
    if model_id in {"dummy_mean", "dummy_clf"}:
        return f"可执行基线，不是 31 章里的独立方法。记录挂在 {chapter} 下只为了对照讲义族，command 中的估计器名称才是实际跑的模型。"
    if model_id in {"ridge", "logistic"}:
        return f"可执行扩展（{DISPLAY_NAME[model_id]}），不是单独一章。记录挂在 {chapter}。"
    if model_id in {"dbscan", "agglomerative"}:
        return "可执行的配套聚类，不是 31 章里的独立方法。无标签，不能记成分类准确率。轮廓系数只描述几何。"
    if model_id in {"weighted_sum", "lag_tree"}:
        return f"可执行配套。记录挂在 {chapter}，不把它说成另一套已全部自动实现的讲义。"
    return "可执行方法。"
