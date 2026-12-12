import pandas as pd

PROFILE_COLUMNS = [
    "age", "tenure", "credit_score", "estimated_salary", "balance",
    "products_number", "credit_card", "active_member", "tx_amount_12m",
    "avg_monthly_tx_2025", "avg_monthly_logins_2025", "recency_days",
    "mobile_tx_share", "complaints_12m", "unresolved_complaints_12m",
    "net_cashflow_12m",
]


def _persona_synthetic(row: pd.Series, overall: pd.Series) -> str:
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


def _persona_kaggle(row: pd.Series, overall: pd.Series) -> str:
    """Kaggle clusters split first on balance (zero vs. ~EUR 110k), then on
    credit card, activity, salary and tenure."""
    if row["balance"] >= overall["balance"]:
        if row["credit_card"] < 0.5:
            return "Card-less Depositors"
        if row["active_member"] >= 0.5:
            if row["estimated_salary"] >= 1.3 * overall["estimated_salary"]:
                return "Affluent Active Savers"
            if row["estimated_salary"] <= 0.7 * overall["estimated_salary"]:
                return "Thrifty Savers"
            return "Engaged Savers"
        return ("Dormant Long-tenure Depositors" if row["tenure"] >= 1.3 * overall["tenure"]
                else "New Inactive Depositors")
    if row["credit_card"] < 0.5:
        return "Debit-only Transactional Users"
    return ("Engaged Everyday Spenders" if row["active_member"] >= 0.5
            else "Inactive Transactional Users")


PERSONA_RULES = {"synthetic": _persona_synthetic, "kaggle": _persona_kaggle}


def profile_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in PROFILE_COLUMNS if c in df.columns]


def name_personas(df: pd.DataFrame, source: str = "synthetic") -> dict:
    cols = profile_columns(df)
    means = df.groupby("segment_id")[cols].mean()
    overall = df[cols].mean()
    rule = PERSONA_RULES[source]
    names, seen = {}, {}
    for seg_id, row in means.iterrows():
        name = rule(row, overall)
        seen[name] = seen.get(name, 0) + 1
        names[seg_id] = name if seen[name] == 1 else f"{name} {seen[name]}"
    return names


def segment_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """One row per segment: size, behaviour, churn, value and priority mix."""
    g = df.groupby(["segment_id", "persona"])
    prof = g[profile_columns(df)].mean()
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
