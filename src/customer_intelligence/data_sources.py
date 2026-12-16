import pandas as pd

from src.customer_intelligence import config, models_bridge


def load_customers(source: str = config.DEFAULT_SOURCE) -> pd.DataFrame:
    path = config.SOURCES[source]["input"]
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path)
    if df["customer_id"].duplicated().any():
        raise ValueError(f"{path.name} has duplicate customer ids")

    df["segment_id"] = models_bridge.cluster(df)
    df["churn_probability"] = models_bridge.predict_churn(df)

    df["customer_id"] = df["customer_id"].astype(str)
    return df.drop(columns=["churn", "split"])
