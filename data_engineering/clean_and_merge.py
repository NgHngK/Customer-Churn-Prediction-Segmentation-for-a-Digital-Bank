"""
Clean synthetic customer data and merge it with the Kaggle dataset.

Uses Son's cleaning functions from cleaning_utils.py.
Reads data from data/kaggle/ and data/synthetic_raw/.
Saves cleaned tables in data/cleaned/ and the merged dataset
in data/final/final_merged.csv.
"""

import json

import pandas as pd

from cleaning_utils import (CHANNEL_MAP, PROJECT_ROOT, build_customer_master, clean_complaints,
                        clean_monthly_behavior)

KAGGLE_PATH = PROJECT_ROOT / "data/kaggle/bank_customer_churn.csv"
SYNTHETIC_DIR = PROJECT_ROOT / "data/synthetic_raw"
OUTPUT_DIR = PROJECT_ROOT / "data/cleaned"
FINAL_DIR = PROJECT_ROOT / "data/final"
MAX_RESOLUTION_DAYS = 120  # same limit as in the generator


def main():
    kaggle = pd.read_csv(KAGGLE_PATH)
    extension = pd.read_csv(SYNTHETIC_DIR / "customer_profile_raw.csv")
    monthly = pd.read_csv(SYNTHETIC_DIR / "monthly_behavior_raw.csv")
    complaints = pd.read_csv(SYNTHETIC_DIR / "customer_complaints_raw.csv")

    stats = {"extension": {"rows_before": len(extension),
                           "dirty_channel_before": int((~extension["preferred_channel"].isin(CHANNEL_MAP.values())).sum())}}
    extension = extension.drop_duplicates("customer_id")
    extension["preferred_channel"] = extension["preferred_channel"].str.strip().str.lower().map(CHANNEL_MAP)
    stats["extension"]["rows_after"] = len(extension)

    # Impossible login counts become missing, then get the customer's own median
    # (cleaning_utils.py alone would give every customer the global 99th percentile)
    # Months without transactions get 0, so dormant customers do not receive their earlier activity
    impossible = monthly["app_login_count"] > 150
    missing_login = monthly["app_login_count"].isna()
    monthly["app_login_count"] = monthly["app_login_count"].mask(impossible)
    unused = monthly["app_login_count"].isna() & (monthly["tx_count"] == 0)
    monthly.loc[unused, "app_login_count"] = 0
    monthly, stats["monthly"] = clean_monthly_behavior(monthly)
    stats["monthly"]["null_login_before"] = int(missing_login.sum())
    stats["monthly"]["outlier_login_before"] = int(impossible.sum())
    complaints, stats["complaints"] = clean_complaints(complaints, MAX_RESOLUTION_DAYS)

    customers = kaggle.merge(extension, on="customer_id", how="left", validate="one_to_one")
    master = build_customer_master(customers, monthly, complaints)
    master["avg_monthly_amount_2025"] = (master["tx_amount_12m"] / master["active_months_2025"]).round(2)
    master["avg_monthly_complaints"] = (master["complaints_12m"] / master["active_months_2025"]).round(4)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    for name, frame in [("customer_profile_clean", customers), ("monthly_behavior_clean", monthly),
                        ("customer_complaints_clean", complaints), ("final_merged", master)]:
        frame.to_csv((FINAL_DIR if name == "final_merged" else OUTPUT_DIR) / f"{name}.csv", index=False)
        print(f"{name}.csv: {frame.shape}")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
