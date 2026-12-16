import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from models.classification.model import models
from models.classification.preprocessing import preprocess as preprocess_classification
from models.clustering.model import train_emeans, train_kmeans
from models.clustering.preprocessing import preprocess as preprocess_clustering
from src.customer_intelligence import config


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
    return preprocess_clustering(df, sel["features"], sel["method"])


def cluster(df: pd.DataFrame) -> np.ndarray:
    """Cluster label per customer, trained as in models/clustering/main.py."""
    sel = selected_clustering()
    train = train_kmeans if sel["model"] == "K-Means" else train_emeans
    with threadpool_limits(limits=2):
        _, labels = train(clustering_matrix(df), sel["k"])
    return np.asarray(labels)


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """Same 80/20 stratified split as final_features.csv, for tables without one."""
    if "split" in df:
        return df
    _, test = train_test_split(df.index, test_size=0.2, random_state=config.RANDOM_STATE, stratify=df["churn"])
    return df.assign(split=np.where(df.index.isin(test), "test", "train"))


def churn_scores(df: pd.DataFrame) -> np.ndarray:
    """Model output per customer, trained as in models/classification/main.py."""
    sel = selected_classifier()
    train = df[df["split"] == "train"]
    X_train, X_all, _ = preprocess_classification(train[sel["features"]], df[sel["features"]])
    weights = compute_sample_weight("balanced", train["churn"])
    with threadpool_limits(limits=2):
        clf = models()[sel["model"]]
        clf.fit(X_train, train["churn"], sample_weight=weights)
    return clf.predict_proba(X_all)[:, 1].astype(float)


def to_probability(scores: np.ndarray, train_churn_rate: float) -> np.ndarray:
    """Undo the balanced class weights, which make the model see 50% churn.

    Keeps the ranking; CLV and value loss need the real churn level.
    """
    churn = scores * train_churn_rate
    return churn / (churn + (1 - scores) * (1 - train_churn_rate))
