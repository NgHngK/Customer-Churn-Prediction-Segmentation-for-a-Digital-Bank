import pandas as pd

from src.customer_intelligence import config

PROFILE_COLUMNS = [
    "age", "tenure", "credit_score", "estimated_salary", "balance",
    "products_number", "credit_card", "active_member", "tx_amount_12m",
    "avg_monthly_tx_2025", "avg_monthly_amount_2025", "avg_monthly_logins_2025",
    "recency_days", "mobile_tx_share", "tx_trend_slope_12m", "failed_tx_rate",
    "complaints_12m", "unresolved_complaints_12m", "net_cashflow_12m",
    "tx_last3_vs_before", "avg_csat_score", "is_dormant",
]


def _persona(row: pd.Series, overall: pd.Series) -> str:
    """Name a cluster by its activity: dormant first, then app logins and
    transaction frequency vs. the whole book. A cluster close to the average on
    both is the mainstream of the portfolio, not an "engaged" group."""
    if row["is_dormant"] >= config.DORMANT_SHARE:
        return "Dormant Customers"
    activity = ["avg_monthly_logins_2025", "avg_monthly_tx_2025"]
    if ((row[activity] / overall[activity] - 1).abs() <= config.PERSONA_TOLERANCE).all():
        return "Mainstream Active Customers"
    logins, tx = row[activity] >= overall[activity]
    if logins and tx:
        return "Engaged Digital Users"
    if not logins and not tx:
        return "Disengaged Low-activity Users"
    return "App-only Browsers" if logins else "Offline Transactors"


def profile_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in PROFILE_COLUMNS if c in df.columns]


def name_personas(df: pd.DataFrame) -> dict:
    cols = profile_columns(df)
    means = df.groupby("segment_id")[cols].mean()
    overall = df[cols].mean()
    names, seen = {}, {}
    for seg_id, row in means.iterrows():
        name = _persona(row, overall)
        seen[name] = seen.get(name, 0) + 1
        names[seg_id] = name if seen[name] == 1 else f"{name} {seen[name]}"
    return names


def segment_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """One row per segment: size, behaviour, predicted churn, value and priority mix."""
    g = df.groupby(["segment_id", "persona"])
    prof = g[profile_columns(df)].mean()
    prof.insert(0, "customers", g.size())
    prof.insert(1, "share_of_customers", prof["customers"] / len(df))
    prof["predicted_churn_rate"] = g["churn_probability"].mean()
    prof["high_risk_share"] = g["risk_tier"].apply(lambda s: (s == "High").mean())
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
