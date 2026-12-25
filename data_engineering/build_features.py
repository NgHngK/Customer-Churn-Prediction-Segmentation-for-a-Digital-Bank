import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from clean_and_merge import FINAL_DIR, OUTPUT_DIR

INCOME_FLOOR = 12_000
DORMANT_DAYS = 60
RECENT_MONTHS = ["2025-10", "2025-11", "2025-12"]
SEED = 42


def last3_vs_before(monthly, column):
    recent = monthly["year_month"].isin(RECENT_MONTHS)
    last3 = monthly[recent].groupby("customer_id")[column].mean()
    before = monthly[~recent].groupby("customer_id")[column].mean()
    return (last3 + 1) / (before + 1)


def add_rfm(df):
    monetary = df["tx_amount_12m"] / df["active_months_2025"]
    df["R_score"] = pd.qcut(df["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    df["F_score"] = pd.qcut(df["avg_monthly_tx_2025"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["M_score"] = pd.qcut(monetary.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    fm = (df["F_score"] + df["M_score"]) / 2
    df["rfm_segment"] = np.select(
        [(df["R_score"] >= 4) & (fm >= 4), (df["R_score"] <= 2) & (fm >= 3.5),
         (df["R_score"] <= 2) & (fm <= 2), (df["R_score"] >= 4) & (fm <= 2)],
        ["Champions", "High value, cooling", "Hibernating", "Recent, low value"], default="Average")
    return df


def build(master, monthly):
    df = master.copy()
    df["age_group"] = pd.cut(df["age"], [0, 29, 39, 49, 59, 120],
                             labels=["18-29", "30-39", "40-49", "50-59", "60+"]).astype(str)
    df["product_group"] = df["products_number"].map({1: "1", 2: "2"}).fillna("3+")
    df["has_balance"] = (df["balance"] > 0).astype(int)
    df["balance_to_income"] = df["balance"] / df["estimated_salary"].clip(lower=INCOME_FLOOR)
    df["inactive_50_plus"] = ((df["age"] >= 50) & (df["active_member"] == 0)).astype(int)
    df["avg_payment"] = df["tx_amount_12m"] / df["successful_tx_12m"].replace(0, np.nan)
    df["is_dormant"] = (df["recency_days"] > DORMANT_DAYS).astype(int)
    for name, column in [("tx", "tx_count"), ("login", "app_login_count")]:
        df[f"{name}_last3_vs_before"] = df["customer_id"].map(last3_vs_before(monthly, column))
    df["has_open_complaint"] = (df["unresolved_complaints_12m"] > 0).astype(int)
    df = add_rfm(df)
    _, test = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=df["churn"])
    df["split"] = np.where(df.index.isin(test), "test", "train")
    return df


def main():
    master = pd.read_csv(FINAL_DIR / "final_merged.csv")
    monthly = pd.read_csv(OUTPUT_DIR / "monthly_behavior_clean.csv")
    features = build(master, monthly)
    features.to_csv(FINAL_DIR / "final_features.csv", index=False)
    print("final_features.csv:", features.shape)


if __name__ == "__main__":
    main()
