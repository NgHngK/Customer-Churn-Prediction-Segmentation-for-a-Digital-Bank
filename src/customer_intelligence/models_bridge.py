"""Reuse the Model team's code (models/clustering, models/classification) as-is.

Neither models/clustering/main.py nor models/classification/main.py writes a
per-customer file, so this module calls their functions directly:

- segments: preprocess(method) + train_kmeans / train_emeans with the method, k
  and model recorded in models/results.json["clustering"]["selected_model"];
  the descriptive cluster label comes from models/clustering/segments.py.
- churn probability: their best model, XGBoost (models/classification/model.py),
  on the "Merged" feature set with their preprocessing. The model needs the
  `churn` label to train; it predicts out-of-fold (5-fold), so every customer
  is scored by a model that never saw their own label.
  Trained WITHOUT the balanced sample weights used in classification/main.py:
  the ranking (AUC) is the same, but weighted scores average ~0.37 against a
  20% churn rate, and CLV / expected loss need calibrated probabilities.

The Model team's folders use bare imports (`from preprocessing import ...`) and
both have a preprocessing.py, so modules are loaded by file path.
"""
import importlib.util
import json
import sys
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


def selected_clustering() -> dict:
    """Method / k / model chosen by models/clustering/main.py."""
    results = json.loads(config.MODEL_RESULTS_FILE.read_text(encoding="utf-8"))
    best = results["clustering"]["selected_model"]
    return {"method": best["method"], "k": int(best["k"]), "model": best["model"]}


def cluster(df: pd.DataFrame) -> tuple[np.ndarray, pd.Series, dict]:
    """Return (cluster labels, Model team's label per cluster, selected config)."""
    pre = _load("ci_clustering_preprocessing", CLUSTERING_DIR / "preprocessing.py")
    model = _load("ci_clustering_model", CLUSTERING_DIR / "model.py")
    sel = selected_clustering()
    train = model.train_kmeans if sel["model"] == "K-Means" else model.train_emeans

    with threadpool_limits(limits=2):
        _, labels = train(pre.preprocess(df, sel["method"]), sel["k"])

    # segments.py does `from preprocessing import features`
    saved = sys.modules.get("preprocessing")
    sys.modules["preprocessing"] = pre
    try:
        segments = _load("ci_clustering_segments", CLUSTERING_DIR / "segments.py")
    finally:
        if saved is None:
            sys.modules.pop("preprocessing", None)
        else:
            sys.modules["preprocessing"] = saved
    profiles = segments.profile_clusters(df.copy(), labels)
    return np.asarray(labels), profiles["persona"], sel


def predict_churn(df: pd.DataFrame) -> pd.Series:
    """Churn probability for every customer from the Model team's XGBoost."""
    pre = _load("ci_classification_preprocessing", CLASSIFICATION_DIR / "preprocessing.py")
    model = _load("ci_classification_model", CLASSIFICATION_DIR / "model.py")

    X = df[pre.base_features + pre.behavior_features].copy()
    # same fill as classification/main.py: no transaction in 2025 -> whole period
    X["recency_days"] = X["recency_days"].fillna(df["active_months_2025"] * 31)
    y = df["churn"].astype(int)

    proba = np.zeros(len(df))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test, _ = pre.preprocess(X.iloc[train_idx], X.iloc[test_idx])
        clf = model.models()["XGBoost"]
        clf.fit(X_train, y.iloc[train_idx])
        proba[test_idx] = clf.predict_proba(X_test)[:, 1]
    return pd.Series(proba, index=df.index)
