"""Load a customer table with a `segment_id` for each supported data source.

- synthetic: data/processed/customer_master_clean.csv + clusters from
  data/processed/customer_segments.csv (output of models/clustering/main.py).
- kaggle: the original Kaggle "Bank Customer Churn" file. No cluster file
  exists for it, so it is clustered here with exactly the method of
  models/clustering (StandardScaler on CLUSTER_FEATURES, K-Means k=8,
  random_state=42, n_init=1).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.customer_intelligence import config
from src.utils import load_data


def load_synthetic() -> pd.DataFrame:
    master = load_data(config.MASTER_FILE)
    seg = load_data(config.SEGMENTS_FILE)[["customer_id", config.SEGMENT_COLUMN]]
    out = master.merge(seg, on="customer_id", how="left", validate="one_to_one")
    if out[config.SEGMENT_COLUMN].isna().any():
        raise ValueError("Some customers have no segment label")
    return out.rename(columns={config.SEGMENT_COLUMN: "segment_id"})


def kmeans_segments(df: pd.DataFrame) -> np.ndarray:
    X = StandardScaler().fit_transform(df[config.CLUSTER_FEATURES]).astype(np.float32)
    model = KMeans(n_clusters=config.N_CLUSTERS, random_state=config.RANDOM_STATE,
                   n_init=1, max_iter=300)
    return model.fit(X).labels_


def load_kaggle() -> pd.DataFrame:
    if not config.KAGGLE_RAW_FILE.is_file():
        raise FileNotFoundError(f"Kaggle file not found: {config.KAGGLE_RAW_FILE}")
    df = pd.read_csv(config.KAGGLE_RAW_FILE)
    if df["customer_id"].duplicated().any() or df.isna().any().any():
        raise ValueError("Kaggle file has duplicate ids or missing values")
    df["customer_id"] = df["customer_id"].astype(str)
    df["segment_id"] = kmeans_segments(df)
    return df


LOADERS = {"synthetic": load_synthetic, "kaggle": load_kaggle}
