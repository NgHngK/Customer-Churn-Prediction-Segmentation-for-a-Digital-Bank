"""Check the Kaggle-based dataset: integrity, consistency, realism and label leakage."""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clean_and_merge import KAGGLE_PATH, OUTPUT_DIR, FINAL_DIR

SNAPSHOT = pd.Timestamp("2025-12-31")
kaggle = pd.read_csv(KAGGLE_PATH)
master = pd.read_csv(FINAL_DIR / "final_merged.csv")
monthly = pd.read_csv(OUTPUT_DIR / "monthly_behavior_clean.csv").sort_values(["customer_id", "year_month"])
tickets = pd.read_csv(OUTPUT_DIR / "customer_complaints_clean.csv")

# 1. Hard rules
by_id = master.set_index("customer_id")
opened = pd.to_datetime(by_id["account_open_date"])
last_tx = pd.to_datetime(by_id["last_tx_date"])
december = monthly[monthly["year_month"] == "2025-12"].set_index("customer_id")["ending_balance"]
previous = monthly.groupby("customer_id")["ending_balance"].shift()
accounting = previous + monthly["monthly_inflow"] - monthly["monthly_outflow"] - monthly["ending_balance"]
first = monthly.groupby("customer_id")["year_month"].min()
ok_tx = monthly[monthly["tx_count"] > monthly["failed_tx_count"]].groupby("customer_id")["year_month"].max()
ticket_open = tickets["customer_id"].map(opened)
ticket_date = pd.to_datetime(tickets["complaint_date"])
checks = {
    "12 Kaggle columns unchanged": master[kaggle.columns].equals(kaggle),
    "Same customers in every table": set(monthly["customer_id"]) == set(kaggle["customer_id"])
                                     and set(tickets["customer_id"]) <= set(kaggle["customer_id"]),
    "One row per customer and month": not monthly.duplicated(["customer_id", "year_month"]).any(),
    "December balance = Kaggle balance": np.allclose(december.reindex(kaggle["customer_id"]), kaggle["balance"]),
    "Balance accounting adds up": accounting.abs().max() < 0.02,
    "No negative values": (monthly.select_dtypes("number") >= 0).all().all(),
    "Spending <= outflow": (monthly["tx_total_amount"] <= monthly["monthly_outflow"] + 0.01).all(),
    "Channels sum to tx_count": (monthly[["mobile_tx_count", "atm_tx_count", "branch_tx_count"]].sum(axis=1)
                                 == monthly["tx_count"]).all(),
    "Failed <= total transactions": (monthly["failed_tx_count"] <= monthly["tx_count"]).all(),
    "Open date matches tenure": (((SNAPSHOT - opened).dt.days // 365) == by_id["tenure"]).all(),
    "First month matches open date": (first == opened.dt.strftime("%Y-%m").clip(lower="2025-01").reindex(first.index)).all(),
    "Last transaction matches monthly data": (last_tx.dt.strftime("%Y-%m").reindex(ok_tx.index) == ok_tx).all(),
    "Last transaction between opening and snapshot": ((last_tx >= opened) & (last_tx <= SNAPSHOT)).all(),
    "Dormant customers (60+ days) are inactive members": (by_id.loc[by_id["recency_days"] > 60, "active_member"] == 0).all(),
    "Resolution between 0 and 120 days, not after snapshot": (
        tickets["resolution_days"].dropna().between(0, 120).all()
        and (ticket_date + pd.to_timedelta(tickets["resolution_days"], unit="D")).dropna().le(SNAPSHOT).all()),
    "Tickets between opening and snapshot": ((ticket_date >= ticket_open) & (ticket_date <= SNAPSHOT)).all(),
}
print("== 1. Hard rules")

for name, passed in checks.items():
    print("PASS" if passed else "FAIL", "-", name)

# 2. Realism
monthly = monthly.merge(kaggle[["customer_id", "churn", "active_member", "balance", "estimated_salary"]], on="customer_id")
print("\n== 2. Realism")
print(monthly.groupby("active_member")[["tx_count", "app_login_count"]].mean().round(1).to_string())
age_group = pd.cut(master["age"], [17, 34, 55, 100], labels=["18-34", "35-55", "56+"])
print(master.groupby(age_group, observed=True)["mobile_tx_share"].mean().round(2).to_string())
print("\nMonthly average, by churn:")
print(monthly.groupby(["year_month", "churn"])[["tx_count", "app_login_count", "ending_balance"]].mean().round(1).unstack().to_string())
positive = monthly[monthly["balance"] > 0]
start_end = positive.groupby("customer_id").agg(first=("ending_balance", "first"), last=("ending_balance", "last"))
print("\nJanuary / December balance (balance > 0):")
print((start_end["first"] / start_end["last"]).describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).round(2).to_string())
print("Highest monthly balance:", f"{monthly['ending_balance'].max():,.0f}")
yearly = monthly.groupby("customer_id").agg(spend=("tx_total_amount", "sum"), income=("estimated_salary", "first"), months=("tx_count", "size"))
ratio = yearly["spend"] / (yearly["income"].clip(lower=12000) * yearly["months"] / 12)
print("Card and transfer spending / gross income:", ratio.describe(percentiles=[0.05, 0.5, 0.95, 0.99]).round(2).to_dict())
print("Kaggle salary below the 12,000 income floor:", int((kaggle["estimated_salary"] < 12000).sum()))
print("Opened the account before age 18:", int((kaggle["age"] - kaggle["tenure"] < 18).sum()))
print("No transaction in 2025:", int((master["tx_count_12m"] == 0).sum()))
print("Recency days:", master["recency_days"].describe(percentiles=[0.5, 0.95]).round(1).to_dict())
print("Complaints:", master.groupby("churn")[["complaints_12m", "unresolved_complaints_12m"]].mean().round(2).to_dict())

idle = master["recency_days"] > 60
print(f"Dormant, no transaction for 60+ days: {idle.sum()} (90+ days: {(master['recency_days'] > 90).sum()}), "
      f"churn {master.loc[idle, 'churn'].mean():.1%}; other inactive members "
      f"{master.loc[~idle & (master['active_member'] == 0), 'churn'].mean():.1%}")
open_days = tickets.loc[tickets["is_resolved"] == 0, "pending_days"]
print(f"Open tickets: {len(open_days) / len(tickets):.1%} of all tickets; open for 90+ days: {(open_days > 90).sum() / len(tickets):.1%}")
print("Resolution days:", tickets["resolution_days"].describe(percentiles=[0.5, 0.75, 0.9, 0.99]).round(1).to_dict())

# 3. Leakage
target = master["churn"]
profile = [c for c in kaggle.columns if c not in ("customer_id", "churn")]
behavior = [c for c in master.columns if c not in [*kaggle.columns, "account_open_date", "last_tx_date"]]


def strength(column):
    keep = master[column].notna()
    auc = roc_auc_score(target[keep], master.loc[keep, column])
    return max(auc, 1 - auc)


print("\n== 3. Leakage: strongest single behavior features (AUC, 0.5 = none)")
single = pd.Series({c: strength(c) for c in behavior if master[c].dtype.kind in "if"}).sort_values(ascending=False)
print(single.head(10).round(3).to_string())
missing = master[behavior].isna().astype(int)
missing = missing.loc[:, missing.any()]
print("Strongest missing-value pattern:",
      round(max(max(a, 1 - a) for a in (roc_auc_score(target, missing[c]) for c in missing)), 3))

print("\nCross-validated AUC:")
folds = StratifiedKFold(5, shuffle=True, random_state=42)

for name, columns in [("Kaggle profile only", profile), ("Behavior only", behavior), ("Both", profile + behavior)]:
    x = master[columns]
    text = [c for c in columns if x[c].dtype.kind not in "if"]
    numeric = [c for c in columns if c not in text]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    linear = make_pipeline(make_column_transformer(
        (encoder, text), (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)),
        LogisticRegression(max_iter=2000))
    trees = make_pipeline(make_column_transformer((encoder, text), remainder="passthrough"),
                          HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=42))
    scores = [cross_val_score(model, x, target, cv=folds, scoring="roc_auc").mean() for model in (linear, trees)]
    print(f"  {name:20s} logistic {scores[0]:.3f} | gradient boosting {scores[1]:.3f}")
