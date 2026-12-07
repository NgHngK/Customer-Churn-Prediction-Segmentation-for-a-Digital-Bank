"""Attach cluster labels, profile each segment and give it a persona name.

Persona names are derived from each cluster's profile with explicit rules, not
hard-coded to cluster ids, so they stay correct if clustering is re-run and the
ids are permuted.
"""
import pandas as pd

from src.customer_intelligence import config
from src.utils import load_data

PROFILE_COLUMNS = [
    "age", "tenure", "credit_score", "estimated_salary", "balance",
    "products_number", "credit_card", "active_member", "tx_amount_12m",
    "avg_monthly_tx_2025", "avg_monthly_logins_2025", "recency_days",
    "mobile_tx_share", "complaints_12m", "unresolved_complaints_12m",
    "net_cashflow_12m",
]


def attach_segments(df: pd.DataFrame) -> pd.DataFrame:
    seg = load_data(config.SEGMENTS_FILE)[["customer_id", config.SEGMENT_COLUMN]]
    out = df.merge(seg, on="customer_id", how="left", validate="one_to_one")
    if out[config.SEGMENT_COLUMN].isna().any():
        raise ValueError("Some customers have no segment label")
    return out.rename(columns={config.SEGMENT_COLUMN: "segment_id"})


def _persona(row: pd.Series, overall: pd.Series) -> str:
    if row["balance"] >= 2.0 * overall["balance"]:
        return "Affluent Savers"
    if row["estimated_salary"] >= 1.6 * overall["estimated_salary"]:
        return "Prosperous Professionals"
    if row["products_number"] >= 2.3 and row["tenure"] >= 6:
        return ("Loyal Card-holding Veterans" if row["credit_card"] >= 0.5
                else "Loyal Debit-only Veterans")
    if row["active_member"] >= 0.5:
        return ("Engaged Card Starters" if row["credit_card"] >= 0.5
                else "Active Basic Users")
    return ("Dormant Card-holders" if row["credit_card"] >= 0.5
            else "Disengaged Single-product Users")


def name_personas(df: pd.DataFrame) -> dict:
    means = df.groupby("segment_id")[PROFILE_COLUMNS].mean()
    overall = df[PROFILE_COLUMNS].mean()
    names, seen = {}, {}
    for seg_id, row in means.iterrows():
        name = _persona(row, overall)
        seen[name] = seen.get(name, 0) + 1
        names[seg_id] = name if seen[name] == 1 else f"{name} {seen[name]}"
    return names


def segment_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """One row per segment: size, behaviour, churn, value and priority mix."""
    g = df.groupby(["segment_id", "persona"])
    prof = g[PROFILE_COLUMNS].mean()
    prof.insert(0, "customers", g.size())
    prof.insert(1, "share_of_customers", prof["customers"] / len(df))
    prof["actual_churn_rate"] = g["churn"].mean()
    prof["avg_churn_probability"] = g["churn_probability"].mean()
    prof["avg_annual_margin"] = g["annual_margin"].mean()
    prof["avg_clv"] = g["clv"].mean()
    prof["avg_clv_potential"] = g["clv_potential"].mean()
    prof["total_clv"] = g["clv"].sum()
    prof["share_of_total_clv"] = prof["total_clv"] / df["clv"].sum()
    prof["expected_value_loss"] = g["expected_value_loss"].sum()
    prof["share_of_value_loss"] = prof["expected_value_loss"] / df["expected_value_loss"].sum()
    prof["high_priority_customers"] = g["is_high_priority"].sum()
    prof["retention_budget"] = g["retention_cost"].sum()
    return prof.reset_index().sort_values("expected_value_loss", ascending=False)
