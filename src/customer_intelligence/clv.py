import numpy as np
import pandas as pd
from src.customer_intelligence import config

def _optional(df: pd.DataFrame, col: str) -> pd.Series | float:
    """Columns the Kaggle data does not have (transactions, complaints) count as 0."""
    return df[col] if col in df.columns else 0.0


def annual_margin(df: pd.DataFrame) -> pd.Series:
    revenue = (
        config.NET_INTEREST_MARGIN * df["balance"]
        + config.TX_FEE_RATE * _optional(df, "tx_amount_12m")
        + config.REVENUE_PER_EXTRA_PRODUCT * (df["products_number"] - 1).clip(lower=0)
        + config.CREDIT_CARD_REVENUE * df["credit_card"]
    )
    cost = config.SERVICE_COST + config.COMPLAINT_COST * _optional(df, "complaints_12m")
    return (revenue - cost).clip(lower=0)

def clv_multiplier(retention) -> np.ndarray:
    """sum_{t=1..H} (r / (1 + d)) ** t, element-wise over retention r."""
    q = np.asarray(retention, dtype=float)[..., None] / (1 + config.DISCOUNT_RATE)
    years = np.arange(1, config.CLV_HORIZON_YEARS + 1)
    return (q ** years).sum(axis=-1)

def add_clv(df: pd.DataFrame, periods_per_year: int) -> pd.DataFrame:
    """periods_per_year: how many churn-label periods make a year (quarter -> 4)."""
    out = df.copy()
    out["annual_margin"] = annual_margin(out)
    out["annual_retention"] = (1 - out["churn_probability"]) ** periods_per_year
    out["clv"] = out["annual_margin"] * clv_multiplier(out["annual_retention"])
    out["clv_potential"] = out["annual_margin"] * clv_multiplier(config.BASELINE_ANNUAL_RETENTION)
    out["expected_value_loss"] = out["churn_probability"] * out["clv_potential"]
    return out
