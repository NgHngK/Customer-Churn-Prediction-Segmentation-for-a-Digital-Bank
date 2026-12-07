"""Combine churn risk and customer value into a retention priority."""
import numpy as np
import pandas as pd

from src.customer_intelligence import config


def risk_tier(p: pd.Series) -> pd.Series:
    return pd.Series(
        np.select([p >= config.HIGH_RISK_THRESHOLD, p >= config.MEDIUM_RISK_THRESHOLD],
                  ["High", "Medium"], "Low"),
        index=p.index,
    )


def value_tier(clv: pd.Series) -> pd.Series:
    hi, lo = clv.quantile(config.HIGH_VALUE_QUANTILE), clv.quantile(config.LOW_VALUE_QUANTILE)
    return pd.Series(np.select([clv >= hi, clv >= lo], ["High", "Medium"], "Low"), index=clv.index)


PRIORITY_MATRIX = {
    ("High", "High"): "P1 - Save now",
    ("High", "Medium"): "P2 - Save efficiently",
    ("Medium", "High"): "P2 - Save efficiently",
    ("High", "Low"): "P3 - Nurture",
    ("Medium", "Medium"): "P3 - Nurture",
    ("Low", "High"): "P3 - Nurture",
}


def add_priority(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["risk_tier"] = risk_tier(out["churn_probability"])
    # value is judged on potential CLV: what the bank would lose if they leave
    out["value_tier"] = value_tier(out["clv_potential"])
    out["priority"] = [PRIORITY_MATRIX.get(k, "P4 - Low touch")
                       for k in zip(out["risk_tier"], out["value_tier"])]
    return out


def flag_high_priority(df: pd.DataFrame) -> pd.DataFrame:
    """High priority = P1/P2 customers whose expected saving beats the cost."""
    out = df.copy()
    out["is_high_priority"] = (
        out["priority"].isin(["P1 - Save now", "P2 - Save efficiently"])
        & (out["expected_net_benefit"] > 0)
    )
    out["priority_rank"] = (
        out["expected_net_benefit"].where(out["is_high_priority"])
        .rank(ascending=False, method="first")
        .astype("Int64")
    )
    return out
