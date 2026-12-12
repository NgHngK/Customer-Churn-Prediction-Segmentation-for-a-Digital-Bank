"""Load a customer table with the Model team's segments and churn predictions.

Sources (config.SOURCES):
- merged:    data/final_data/customer_master_merged.csv - Kaggle customers +
             synthetic behaviour, the file models/ trains on.
- synthetic: data/processed/customer_master_clean.csv - fully synthetic
             customers from Data Engineering.

`segment_id` / `segment_label` and `churn_probability` come from the Model
team's code (see models_bridge.py). The `churn` label is only passed to the
model for training and is dropped before the table is returned, so no later
step can use it.
"""
import pandas as pd

from src.customer_intelligence import config, models_bridge


def _add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """customer_master_clean.csv lacks two features the Model team uses. Build
    them as in customer_master_merged.csv: 12-month totals / active months."""
    out = df.copy()
    months = out["active_months_2025"].clip(lower=1)
    if "avg_monthly_amount_2025" not in out:
        out["avg_monthly_amount_2025"] = out["tx_amount_12m"] / months
    if "avg_monthly_complaints" not in out:
        out["avg_monthly_complaints"] = out["complaints_12m"] / months
    return out


def load_customers(source: str = config.DEFAULT_SOURCE) -> pd.DataFrame:
    path = config.SOURCES[source]["input"]
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path)
    if df["customer_id"].duplicated().any():
        raise ValueError(f"{path.name} has duplicate customer ids")
    df = _add_model_features(df)

    labels, cluster_names, _ = models_bridge.cluster(df)
    df["segment_id"] = labels
    df["segment_label"] = df["segment_id"].map(cluster_names)
    df["churn_probability"] = models_bridge.predict_churn(df)

    df["customer_id"] = df["customer_id"].astype(str)
    return df.drop(columns="churn")
