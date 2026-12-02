"""
Module 3 — Data Cleaning & Analytical Base Table Pipeline (v2)
Digital Bank Customer Churn Prediction & Segmentation Project

Reads the three raw synthetic tables from `data/raw/`:
  - data/raw/customers_raw.csv
  - data/raw/monthly_behavior_raw.csv
  - data/raw/customer_complaints_raw.csv

Applies documented, deterministic cleaning rules:
  1. Deduplication on primary/composite keys
  2. Standardization of inconsistent categorical values (`country`, `preferred_channel`, `complaint_category`)
  3. Treatment of invalid values & outliers (`age`, `balance`, `tx_total_amount`, `app_login_count`, `resolution_days`)
  4. Domain-aware imputation of missing values (`email`, `credit_score`, `app_login_count`, `tx_total_amount`, `resolution_days`, `satisfaction_score`)
  5. Strict temporal integrity validation (0 transactions/complaints before `account_open_date`)
  6. Builds `customer_master_clean.csv` with full-year OLS trend slopes (`tx_trend_slope_12m`,
     `login_trend_slope_12m`), volatility (`tx_cv_12m`), RFM, and complaint aggregates.

Exports:
  - data/processed/customers_clean.csv
  - data/processed/monthly_behavior_clean.csv
  - data/processed/customer_complaints_clean.csv
  - data/processed/customer_master_clean.csv
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SNAPSHOT_DATE = pd.Timestamp("2025-12-31")

COUNTRY_MAP = {
    "france": "France",
    "fr": "France",
    "germany": "Germany",
    "de": "Germany",
    "spain": "Spain",
    "es": "Spain",
}

CHANNEL_MAP = {
    "mobile app": "Mobile App",
    "mobile_app": "Mobile App",
    "app": "Mobile App",
    "atm": "ATM",
    "a.t.m.": "ATM",
    "branch": "Branch",
}

COMPLAINT_CAT_MAP = {
    "app bug": "App Bug",
    "fee dispute": "Fee Dispute",
    "card issue": "Card Issue",
    "transfer delay": "Transfer Delay",
    "account access": "Account Access",
    "product terms": "Product Terms",
}


def clean_customers(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw_df.copy()
    stats: dict = {
        "rows_before": len(df),
        "dups_before": int(df.duplicated(subset=["customer_id"]).sum()),
        "nulls_before": int(df.isna().sum().sum()),
        "invalid_age_before": int(((df["age"] < 18) | (df["age"] > 95)).sum()),
        "neg_balance_before": int((df["balance"] < 0).sum()),
        "dirty_country_before": int((~df["country"].isin(["France", "Germany", "Spain"])).sum()),
        "dirty_channel_before": int((~df["preferred_channel"].isin(["Mobile App", "ATM", "Branch"])).sum()),
        "age_min_before": int(df["age"].min()),
        "age_max_before": int(df["age"].max()),
        "balance_min_before": float(df["balance"].min()),
    }

    # 1. Drop duplicates on customer_id
    df = df.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)

    # 2. Standardize country & preferred_channel
    df["country"] = (
        df["country"].astype(str).str.strip().str.lower().map(COUNTRY_MAP).fillna("France")
    )
    df["preferred_channel"] = (
        df["preferred_channel"].astype(str).str.strip().str.lower().map(CHANNEL_MAP).fillna("Mobile App")
    )

    # 3. Fix invalid ages (<18 or >95) using median age of valid records
    valid_age_mask = (df["age"] >= 18) & (df["age"] <= 95)
    median_age = int(round(df.loc[valid_age_mask, "age"].median()))
    df.loc[~valid_age_mask, "age"] = median_age
    df["tenure"] = np.minimum(df["tenure"], df["age"] - 18)

    # 4. Fix negative balances (ETL sign glitch -> absolute value)
    df["balance"] = df["balance"].abs().round(2)

    # 5. Impute missing email & add indicator flag
    df["email_missing_flag"] = df["email"].isna().astype(int)
    df["email"] = df["email"].fillna("unknown@missing.local")

    # 6. Impute missing credit_score with median by country
    df["credit_score"] = (
        df.groupby("country")["credit_score"]
        .transform(lambda s: s.fillna(s.median()))
        .round()
        .astype(int)
    )

    stats.update(
        {
            "rows_after": len(df),
            "dups_after": int(df.duplicated(subset=["customer_id"]).sum()),
            "nulls_after": int(df.isna().sum().sum()),
            "invalid_age_after": int(((df["age"] < 18) | (df["age"] > 95)).sum()),
            "neg_balance_after": int((df["balance"] < 0).sum()),
            "dirty_country_after": int((~df["country"].isin(["France", "Germany", "Spain"])).sum()),
            "dirty_channel_after": int((~df["preferred_channel"].isin(["Mobile App", "ATM", "Branch"])).sum()),
            "age_min_after": int(df["age"].min()),
            "age_max_after": int(df["age"].max()),
            "balance_min_after": float(df["balance"].min()),
        }
    )
    return df, stats


def clean_monthly_behavior(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw_df.copy()
    stats: dict = {
        "rows_before": len(df),
        "dups_before": int(df.duplicated(subset=["customer_id", "year_month"]).sum()),
        "null_login_before": int(df["app_login_count"].isna().sum()),
        "null_amt_before": int(df["tx_total_amount"].isna().sum()),
        "neg_amt_before": int((df["tx_total_amount"] < 0).sum()),
        "outlier_login_before": int((df["app_login_count"] > 150).sum()),
        "login_max_before": float(df["app_login_count"].max()),
        "amt_min_before": float(df["tx_total_amount"].min()),
    }

    # 1. Drop duplicates on (customer_id, year_month)
    df = df.drop_duplicates(subset=["customer_id", "year_month"], keep="first").reset_index(drop=True)

    # 2. Fix negative tx_total_amount
    df["tx_total_amount"] = df["tx_total_amount"].abs()

    # 3. Impute missing tx_total_amount
    valid_tx = df[(df["tx_count"] > 0) & (df["tx_total_amount"].notna())]
    cust_ticket = (valid_tx["tx_total_amount"] / valid_tx["tx_count"]).groupby(valid_tx["customer_id"]).median()
    global_ticket = float((valid_tx["tx_total_amount"] / valid_tx["tx_count"]).median())

    miss_amt = df["tx_total_amount"].isna()
    zero_tx_miss = miss_amt & (df["tx_count"] == 0)
    pos_tx_miss = miss_amt & (df["tx_count"] > 0)
    df.loc[zero_tx_miss, "tx_total_amount"] = 0.0
    imputed_tickets = df.loc[pos_tx_miss, "customer_id"].map(cust_ticket).fillna(global_ticket)
    df.loc[pos_tx_miss, "tx_total_amount"] = (df.loc[pos_tx_miss, "tx_count"] * imputed_tickets).round(2)

    # 4. Cap extreme app_login_count outliers (> 150 -> P99 of valid range)
    p99_login = float(df.loc[df["app_login_count"] <= 150, "app_login_count"].quantile(0.99))
    df.loc[df["app_login_count"] > 150, "app_login_count"] = p99_login

    # 5. Impute missing app_login_count using customer median (fallback: global median)
    cust_med_login = df.groupby("customer_id")["app_login_count"].transform("median")
    global_med_login = float(df["app_login_count"].median())
    df["app_login_count"] = df["app_login_count"].fillna(cust_med_login).fillna(global_med_login).round().astype(int)

    df["tx_total_amount"] = df["tx_total_amount"].round(2)

    stats.update(
        {
            "rows_after": len(df),
            "dups_after": int(df.duplicated(subset=["customer_id", "year_month"]).sum()),
            "null_login_after": int(df["app_login_count"].isna().sum()),
            "null_amt_after": int(df["tx_total_amount"].isna().sum()),
            "neg_amt_after": int((df["tx_total_amount"] < 0).sum()),
            "outlier_login_after": int((df["app_login_count"] > 150).sum()),
            "login_max_after": int(df["app_login_count"].max()),
            "amt_min_after": float(df["tx_total_amount"].min()),
        }
    )
    return df, stats


def clean_complaints(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw_df.copy()
    valid_cats = set(COMPLAINT_CAT_MAP.values())
    stats: dict = {
        "rows_before": len(df),
        "dups_before": int(df.duplicated(subset=["ticket_id"]).sum()),
        "null_sat_before": int(df["satisfaction_score"].isna().sum()),
        "null_res_before": int(df["resolution_days"].isna().sum()),
        "dirty_cat_before": int((~df["complaint_category"].isin(valid_cats)).sum()),
        "invalid_res_before": int(((df["resolution_days"] < 1) | (df["resolution_days"] > 35)).sum()),
        "res_min_before": float(df["resolution_days"].min()),
        "res_max_before": float(df["resolution_days"].max()),
    }

    # 1. Drop duplicate tickets
    df = df.drop_duplicates(subset=["ticket_id"], keep="first").reset_index(drop=True)

    # 2. Standardize complaint_category
    df["complaint_category"] = (
        df["complaint_category"]
        .astype(str)
        .str.strip()
        .str.replace("_", " ", regex=False)
        .str.lower()
        .map(COMPLAINT_CAT_MAP)
        .fillna("App Bug")
    )

    # 3. Treat invalid resolution_days
    neg_res = df["resolution_days"] < 0
    df.loc[neg_res, "resolution_days"] = df.loc[neg_res, "resolution_days"].abs()
    df["resolution_days"] = df["resolution_days"].clip(lower=1, upper=35)

    # 4. Impute missing resolution_days with median by is_resolved
    df["resolution_days"] = (
        df.groupby("is_resolved")["resolution_days"]
        .transform(lambda s: s.fillna(s.median()))
        .round()
        .astype(int)
    )

    # 5. Impute missing satisfaction_score with median by is_resolved + flag
    df["csat_missing_flag"] = df["satisfaction_score"].isna().astype(int)
    df["satisfaction_score"] = (
        df.groupby("is_resolved")["satisfaction_score"]
        .transform(lambda s: s.fillna(s.median()))
        .round()
        .astype(int)
    )

    stats.update(
        {
            "rows_after": len(df),
            "dups_after": int(df.duplicated(subset=["ticket_id"]).sum()),
            "null_sat_after": int(df["satisfaction_score"].isna().sum()),
            "null_res_after": int(df["resolution_days"].isna().sum()),
            "dirty_cat_after": int((~df["complaint_category"].isin(valid_cats)).sum()),
            "invalid_res_after": int(((df["resolution_days"] < 1) | (df["resolution_days"] > 35)).sum()),
            "res_min_after": int(df["resolution_days"].min()),
            "res_max_after": int(df["resolution_days"].max()),
        }
    )
    return df, stats


def _series_ols_slope_and_cv(y: np.ndarray) -> tuple[float, float]:
    """
    Compute normalized OLS linear regression slope (monthly relative change) and
    coefficient of variation (volatility) across a customer's active months.
    """
    n = len(y)
    mean_y = float(y.mean()) if n > 0 else 0.0
    if n < 3 or mean_y <= 1e-6:
        return 0.0, 0.0
    x = np.arange(n, dtype=float)
    x_c = x - x.mean()
    denom = float(np.dot(x_c, x_c))
    slope = float(np.dot(x_c, y - mean_y) / denom) if denom > 1e-9 else 0.0
    norm_slope = slope / mean_y
    cv = float(y.std(ddof=0) / mean_y)
    return norm_slope, cv


def build_customer_master(
    cust_df: pd.DataFrame, mon_df: pd.DataFrame, comp_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Build the 10,000-row analytical base table (`customer_master_clean.csv`) combining:
      - Clean customer demographics & account profile
      - RFM metrics (`recency_days`, `tx_count_12m`, `tx_amount_12m`)
      - Fair tenure-aware monthly averages (`active_months_2025`, `avg_monthly_tx_2025`)
      - Full-year OLS linear trend slopes (`tx_trend_slope_12m`, `login_trend_slope_12m`)
        & volatility (`tx_cv_12m`) capturing mid-year fluctuations reliably
      - H2/H1 and Q4/Q3 ratios
      - Complaint & channel usage aggregates
    """
    master = cust_df.copy()
    master["recency_days"] = (SNAPSHOT_DATE - pd.to_datetime(master["last_tx_date"])).dt.days

    # Sort monthly data chronologically for exact OLS slope computation
    mon_sorted = mon_df.sort_values(["customer_id", "year_month"])

    mon_agg = (
        mon_sorted.groupby("customer_id")
        .agg(
            active_months_2025=("year_month", "count"),
            tx_count_12m=("tx_count", "sum"),
            tx_amount_12m=("tx_total_amount", "sum"),
            avg_monthly_tx_2025=("tx_count", "mean"),
            avg_monthly_logins_2025=("app_login_count", "mean"),
            mobile_tx_12m=("mobile_tx_count", "sum"),
            atm_tx_12m=("atm_tx_count", "sum"),
            branch_tx_12m=("branch_tx_count", "sum"),
            failed_tx_12m=("failed_tx_count", "sum"),
        )
        .reset_index()
    )

    # Full-year OLS trend slopes & CV per customer across active months
    trend_rows = []
    for cid, grp in mon_sorted.groupby("customer_id", sort=False):
        tx_slope, tx_cv = _series_ols_slope_and_cv(grp["tx_count"].to_numpy(dtype=float))
        login_slope, _ = _series_ols_slope_and_cv(grp["app_login_count"].to_numpy(dtype=float))
        trend_rows.append((cid, round(tx_slope, 4), round(login_slope, 4), round(tx_cv, 4)))

    ols_df = pd.DataFrame(
        trend_rows,
        columns=["customer_id", "tx_trend_slope_12m", "login_trend_slope_12m", "tx_cv_12m"],
    )

    # Half-year (H2 vs H1) & Quarter (Q4 vs Q3) mean-based ratios (safe for partial-year accounts)
    mon_sorted["m_num"] = mon_sorted["year_month"].str[-2:].astype(int)
    h1 = mon_sorted[mon_sorted["m_num"] <= 6].groupby("customer_id")["tx_count"].mean().rename("tx_avg_h1")
    h2 = mon_sorted[mon_sorted["m_num"] >= 7].groupby("customer_id")["tx_count"].mean().rename("tx_avg_h2")
    q3 = mon_sorted[mon_sorted["m_num"].isin([7, 8, 9])].groupby("customer_id")["tx_count"].mean().rename("tx_avg_q3")
    q4 = mon_sorted[mon_sorted["m_num"].isin([10, 11, 12])].groupby("customer_id")["tx_count"].mean().rename("tx_avg_q4")

    period_df = pd.concat([h1, h2, q3, q4], axis=1).reset_index()
    period_df["tx_h2_vs_h1_ratio"] = np.where(
        period_df["tx_avg_h1"].notna(),
        ((period_df["tx_avg_h2"].fillna(0) + 1.0) / (period_df["tx_avg_h1"] + 1.0)).round(3),
        1.0,
    )
    period_df["tx_q4_vs_q3_ratio"] = np.where(
        period_df["tx_avg_q3"].notna(),
        ((period_df["tx_avg_q4"].fillna(0) + 1.0) / (period_df["tx_avg_q3"] + 1.0)).round(3),
        1.0,
    )

    # Complaint aggregates
    comp_agg = (
        comp_df.groupby("customer_id")
        .agg(
            complaints_12m=("ticket_id", "count"),
            unresolved_complaints_12m=("is_resolved", lambda s: int((s == 0).sum())),
            avg_resolution_days=("resolution_days", "mean"),
            avg_csat_score=("satisfaction_score", "mean"),
        )
        .reset_index()
    )

    master = (
        master.merge(mon_agg, on="customer_id", how="left")
        .merge(ols_df, on="customer_id", how="left")
        .merge(period_df[["customer_id", "tx_h2_vs_h1_ratio", "tx_q4_vs_q3_ratio"]], on="customer_id", how="left")
        .merge(comp_agg, on="customer_id", how="left")
    )

    master["complaints_12m"] = master["complaints_12m"].fillna(0).astype(int)
    master["unresolved_complaints_12m"] = master["unresolved_complaints_12m"].fillna(0).astype(int)
    master["avg_resolution_days"] = master["avg_resolution_days"].fillna(0.0).round(2)
    master["avg_csat_score"] = master["avg_csat_score"].fillna(0.0).round(2)
    master["tx_amount_12m"] = master["tx_amount_12m"].round(2)
    master["avg_monthly_tx_2025"] = master["avg_monthly_tx_2025"].round(2)
    master["avg_monthly_logins_2025"] = master["avg_monthly_logins_2025"].round(2)
    master["mobile_tx_share"] = np.where(
        master["tx_count_12m"] > 0,
        (master["mobile_tx_12m"] / master["tx_count_12m"]).round(3),
        0.0,
    )
    master["failed_tx_rate"] = np.where(
        master["tx_count_12m"] > 0,
        (master["failed_tx_12m"] / master["tx_count_12m"]).round(4),
        0.0,
    )
    return master


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading raw synthetic tables from data/raw/ ...")
    cust_raw = pd.read_csv(RAW_DIR / "customers_raw.csv")
    mon_raw = pd.read_csv(RAW_DIR / "monthly_behavior_raw.csv")
    comp_raw = pd.read_csv(RAW_DIR / "customer_complaints_raw.csv")

    print("[2/4] Cleaning tables & tracking Before/After metrics ...")
    cust_clean, c_stats = clean_customers(cust_raw)
    mon_clean, m_stats = clean_monthly_behavior(mon_raw)
    comp_clean, t_stats = clean_complaints(comp_raw)

    # Strict temporal integrity assertions
    open_ym = dict(zip(cust_clean["customer_id"], cust_clean["account_open_date"].str[:7]))
    open_dt = dict(zip(cust_clean["customer_id"], cust_clean["account_open_date"]))
    assert (mon_clean["year_month"] >= mon_clean["customer_id"].map(open_ym)).all(), "Temporal violation in monthly_behavior_clean!"
    assert (cust_clean["last_tx_date"] >= cust_clean["account_open_date"]).all(), "Temporal violation in last_tx_date!"
    assert (comp_clean["complaint_date"] >= comp_clean["customer_id"].map(open_dt)).all(), "Temporal violation in customer_complaints_clean!"
    print("      Temporal integrity check: PASS (0 pre-open records).")

    print("[3/4] Building 10,000-row customer_master_clean.csv (with OLS full-year trends) ...")
    master_clean = build_customer_master(cust_clean, mon_clean, comp_clean)

    print("[4/4] Saving processed CSVs ...")
    outputs = [
        ("customers_clean.csv", cust_clean),
        ("monthly_behavior_clean.csv", mon_clean),
        ("customer_complaints_clean.csv", comp_clean),
        ("customer_master_clean.csv", master_clean),
    ]
    for name, df in outputs:
        out_path = PROCESSED_DIR / name
        df.to_csv(out_path, index=False)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"  - {name:30s} | {len(df):>7,} rows x {df.shape[1]:>2} cols | nulls={int(df.isna().sum().sum())} | {size_mb:.2f} MB")

    print("\n=== Cleaning Audit Summary (JSON) ===")
    print(json.dumps({"customers": c_stats, "monthly_behavior": m_stats, "complaints": t_stats}, indent=2))


if __name__ == "__main__":
    main()
