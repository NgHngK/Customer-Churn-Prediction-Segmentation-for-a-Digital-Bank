"""Business KPIs: churn rate, CLV and retention cost.

- Churn rate            : share of customers who churn in the next quarter.
                          Reported both as observed (label) and predicted
                          (mean churn probability).
- CLV                   : see clv.py (risk-adjusted and potential).
- Retention cost        : contact cost + incentive per targeted customer,
                          by priority tier (config.RETENTION_ACTIONS).
- Derived               : expected value loss, expected value saved,
                          cost per saved customer, campaign ROI.
"""
import pandas as pd

from src.customer_intelligence import config


def add_retention_economics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    act = pd.DataFrame(config.RETENTION_ACTIONS).T.loc[out["priority"]].reset_index(drop=True)
    act.index = out.index
    incentive = (act["share"] * out["annual_margin"]).clip(lower=act["lo"], upper=act["hi"])
    out["retention_cost"] = act["contact"] + incentive
    out["assumed_save_rate"] = act["save_rate"]
    out["expected_customers_saved"] = out["churn_probability"] * out["assumed_save_rate"]
    out["expected_value_saved"] = out["expected_customers_saved"] * out["clv_potential"]
    out["expected_net_benefit"] = out["expected_value_saved"] - out["retention_cost"]
    return out


def portfolio_kpis(df: pd.DataFrame, target: pd.Series | None = None) -> dict:
    """KPIs for the whole book. `target` restricts the retention campaign."""
    camp = df if target is None else df[target]
    saved = camp["expected_customers_saved"].sum()
    cost = camp["retention_cost"].sum()
    value_saved = camp["expected_value_saved"].sum()
    return {
        "customers": len(df),
        "observed_churn_rate": df["churn"].mean(),
        "predicted_churn_rate": df["churn_probability"].mean(),
        "avg_annual_margin": df["annual_margin"].mean(),
        "avg_clv": df["clv"].mean(),
        "total_clv": df["clv"].sum(),
        "avg_clv_potential": df["clv_potential"].mean(),
        "expected_value_loss": df["expected_value_loss"].sum(),
        "campaign_customers": len(camp),
        "retention_cost": cost,
        "retention_cost_per_customer": cost / max(len(camp), 1),
        "expected_customers_saved": saved,
        "cost_per_saved_customer": cost / saved if saved else float("nan"),
        "expected_value_saved": value_saved,
        "campaign_roi": (value_saved - cost) / cost if cost else float("nan"),
    }


def kpis(df: pd.DataFrame) -> pd.DataFrame:
    """KPI table: whole book vs. high-priority campaign only."""
    return pd.DataFrame({
        "contact_every_tier": portfolio_kpis(df),
        "high_priority_only": portfolio_kpis(df, df["is_high_priority"]),
    })
