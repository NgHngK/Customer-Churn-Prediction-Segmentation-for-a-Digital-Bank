import numpy as np
import pandas as pd

from src.customer_intelligence import config, models_bridge


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same formulas as final_features.csv, for tables without the engineered columns."""
    def ratio(a, b):
        return df[a] / df[b].replace(0, np.nan)

    features = {
        "age_group": pd.cut(df["age"], [0, 29, 39, 49, 59, 120],
                            labels=["18-29", "30-39", "40-49", "50-59", "60+"]).astype(str),
        "product_group": df["products_number"].map({1: "1", 2: "2"}).fillna("3+"),
        "balance_to_income": df["balance"] / df["estimated_salary"].clip(lower=12_000),
        "inactive_50_plus": ((df["age"] >= 50) & (df["active_member"] == 0)).astype(int),
        "is_dormant": (df["recency_days"] > 60).astype(int),
        "avg_payment": ratio("tx_amount_12m", "successful_tx_12m"),
        "avg_monthly_amount_2025": ratio("tx_amount_12m", "active_months_2025").round(2),
        "avg_monthly_complaints": ratio("complaints_12m", "active_months_2025").round(4),
    }
    return df.assign(**{k: v for k, v in features.items() if k not in df.columns})


def load_customers(source: str = config.DEFAULT_SOURCE) -> pd.DataFrame:
    path = config.SOURCES[source]["input"]
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path)
    if df["customer_id"].duplicated().any():
        raise ValueError(f"{path.name} has duplicate customer ids")

    df = models_bridge.add_split(add_model_features(df))

    df["segment_id"] = models_bridge.cluster(df)
    df["churn_score"] = models_bridge.churn_scores(df)
    train_churn_rate = df.loc[df["split"] == "train", "churn"].mean()
    df["churn_probability"] = models_bridge.to_probability(df["churn_score"], train_churn_rate)

    df["customer_id"] = df["customer_id"].astype(str)
    return df.drop(columns="churn")
