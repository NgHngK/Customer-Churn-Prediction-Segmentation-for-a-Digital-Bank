"""Customer Intelligence pipeline.

Run from the project root:
    python -m src.customer_intelligence.pipeline                   # final_data/customer_master_merged.csv
    python -m src.customer_intelligence.pipeline --data synthetic  # processed/customer_master_clean.csv

Segments and churn probabilities come from the Model team's code (see
models_bridge.py); the `churn` label of the data is not used here.
"""
import argparse

import pandas as pd

from src.customer_intelligence import config
from src.customer_intelligence.clv import add_clv
from src.customer_intelligence.data_sources import load_customers
from src.customer_intelligence.kpi import add_retention_economics, kpis
from src.customer_intelligence.prioritization import add_priority, flag_high_priority
from src.customer_intelligence.recommendation import (
    add_recommended_action, segment_recommendations)
from src.customer_intelligence.segment_analysis import name_personas, segment_profiles

DATASET_COLUMNS = [
    "customer_id", "country", "gender", "age", "tenure", "credit_score",
    "estimated_salary", "balance", "products_number", "credit_card",
    "active_member", "preferred_channel", "tx_amount_12m",
    "avg_monthly_tx_2025", "avg_monthly_logins_2025", "mobile_tx_share",
    "recency_days", "complaints_12m",
    "segment_id", "segment_label", "persona", "churn_probability",
    "risk_tier", "annual_margin", "annual_retention", "clv", "clv_potential",
    "value_tier", "expected_value_loss", "priority", "retention_cost",
    "assumed_save_rate", "expected_value_saved", "expected_net_benefit",
    "is_high_priority", "priority_rank", "recommended_action",
    "recommended_offer", "recommended_channel",
]


def priority_summary(df: pd.DataFrame) -> pd.DataFrame:
    s = df.groupby("priority").agg(
        customers=("customer_id", "size"),
        predicted_churn_rate=("churn_probability", "mean"),
        avg_clv_potential=("clv_potential", "mean"),
        expected_value_loss=("expected_value_loss", "sum"),
        retention_cost=("retention_cost", "sum"),
        expected_customers_saved=("expected_customers_saved", "sum"),
        expected_value_saved=("expected_value_saved", "sum"),
        high_priority=("is_high_priority", "sum"),
    )
    s["roi"] = (s["expected_value_saved"] - s["retention_cost"]) / s["retention_cost"]
    return s


def build(source: str = config.DEFAULT_SOURCE) -> dict:
    df = load_customers(source)
    df["persona"] = df["segment_id"].map(name_personas(df))
    df = add_clv(df, config.SOURCES[source]["periods_per_year"])
    df = add_priority(df)
    df = add_retention_economics(df)
    df = flag_high_priority(df)
    df = add_recommended_action(df)

    profiles = segment_profiles(df)
    columns = [c for c in DATASET_COLUMNS if c in df.columns]
    return {
        "dataset": df[columns],
        "kpis": kpis(df),
        "profiles": profiles,
        "recommendations": segment_recommendations(profiles),
        "high_priority": df[df["is_high_priority"]].sort_values("priority_rank")[columns],
        "priority_matrix": pd.crosstab(df["risk_tier"], df["value_tier"]),
        "priority_summary": priority_summary(df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=sorted(config.SOURCES), default=config.DEFAULT_SOURCE)
    source = parser.parse_args().data
    res = build(source)
    out = config.SOURCES[source]["output_dir"]
    dataset_path = config.SOURCES[source]["dataset"]
    out.mkdir(parents=True, exist_ok=True)
    res["dataset"].to_csv(dataset_path, index=False)
    res["kpis"].to_csv(out / "kpi_summary.csv")
    res["profiles"].to_csv(out / "segment_profiles.csv", index=False)
    res["recommendations"].to_csv(out / "segment_recommendations.csv", index=False)
    res["high_priority"].to_csv(out / "high_priority_customers.csv", index=False)
    res["priority_summary"].to_csv(out / "priority_summary.csv")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(f"Data: {source} ({config.SOURCES[source]['input'].name})")
    print("\nKPIs\n", res["kpis"].round(3).to_string())
    print("\nRisk x value\n", res["priority_matrix"].to_string())
    print("\nPriority summary\n", res["priority_summary"].round(3).to_string())
    cols = ["segment_id", "persona", "customers", "predicted_churn_rate", "high_risk_share",
            "avg_clv", "share_of_total_clv", "share_of_value_loss", "high_priority_customers"]
    print("\nSegments\n", res["profiles"][cols].round(3).to_string(index=False))
    print(f"\nSaved dataset to {dataset_path} and tables to {out}")


if __name__ == "__main__":
    main()
