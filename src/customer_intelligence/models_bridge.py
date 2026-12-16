import importlib.util
import json
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.customer_intelligence import config

CLUSTERING_DIR = config.MODELS_DIR / "clustering"
CLASSIFICATION_DIR = config.MODELS_DIR / "classification"


def _load(name: str, path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected_clustering() -> dict:
    """Features / method / k / model chosen by models/clustering/main.py."""
    results = _read_json(config.CLUSTERING_RESULTS_FILE)
    best = results["selected_model"]
    if best["pca_target"] is not None:
        raise NotImplementedError("The selected clustering uses PCA, which is not supported here")
    return {"method": best["method"], "k": int(best["k"]), "model": best["model"],
            "features": results["features"], "silhouette": best["silhouette"],
            "stability": best["stability"]}


def selected_classifier() -> dict:
    """Best model and feature set by ROC-AUC, as in models/classification/main.py."""
    results = _read_json(config.CLASSIFICATION_RESULTS_FILE)
    best = max(results, key=lambda r: (r["roc_auc"], r["pr_auc"]))
    if best["pca_target"] is not None:
        raise NotImplementedError("The selected classifier uses PCA, which is not supported here")
    features = _read_json(config.CLASSIFICATION_FEATURES_FILE)[best["dataset"]]
    return {"model": best["model"], "feature_set": best["dataset"], "features": features,
            "roc_auc": best["roc_auc"]}


def clustering_matrix(df: pd.DataFrame) -> np.ndarray:
    """The matrix the selected clustering is trained on."""
    sel = selected_clustering()
    pre = _load("ci_clustering_preprocessing", CLUSTERING_DIR / "preprocessing.py")
    return pre.preprocess(df, sel["features"], sel["method"])


def cluster(df: pd.DataFrame) -> np.ndarray:
    """Cluster label per customer."""
    sel = selected_clustering()
    model = _load("ci_clustering_model", CLUSTERING_DIR / "model.py")
    train = model.train_kmeans if sel["model"] == "K-Means" else model.train_emeans
    with threadpool_limits(limits=2):
        _, labels = train(clustering_matrix(df), sel["k"])
    return np.asarray(labels)


def predict_churn(df: pd.DataFrame) -> pd.Series:
    """Out-of-fold churn probability for every customer."""
    sel = selected_classifier()
    pre = _load("ci_classification_preprocessing", CLASSIFICATION_DIR / "preprocessing.py")
    model = _load("ci_classification_model", CLASSIFICATION_DIR / "model.py")

    X = df[sel["features"]]
    y = df["churn"].astype(int)
    proba = np.zeros(len(df))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test, _ = pre.preprocess(X.iloc[train_idx], X.iloc[test_idx])
        clf = model.models()[sel["model"]]
        clf.fit(X_train, y.iloc[train_idx])
        proba[test_idx] = clf.predict_proba(X_test)[:, 1]
    return pd.Series(proba, index=df.index)
