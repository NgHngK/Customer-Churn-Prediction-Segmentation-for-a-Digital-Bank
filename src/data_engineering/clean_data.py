"""
Module 3 — Data Cleaning & Analytical Base Table Pipeline (v3 — Causal & Leakage-Free)
Digital Bank Customer Churn Prediction & Segmentation Project

Reads the three raw synthetic tables from `data/raw/`:
  - data/raw/customers_raw.csv
  - data/raw/monthly_behavior_raw.csv
  - data/raw/customer_complaints_raw.csv

Applies documented, deterministic cleaning rules:
  1. Deduplication on primary/composite keys
  2. Standardization of inconsistent categorical values (`country`, `preferred_channel`, `complaint_category`)
  3. Treatment of invalid values & outliers (`age`, `balance`, `tx_total_amount`, `app_login_count`, `resolution_days`)
  4. Successful-only spend imputation (`successful_tx_count = tx_count - failed_tx_count`)
  5. Strict snapshot cutoff (`<= 2025-12-31`) on complaint resolution & CSAT (unresolved tickets keep `NaN` CSAT)
  6. Unbiased OLS trend computation in `customer_master_clean.csv`:
     - Excludes partial opening months (`open_year == 2025` & `open_day > 1`)
     - Leaves `tx_trend_slope_12m`, `login_trend_slope_12m`, `tx_cv_12m` as `NaN` when `< 3` full months,
       paired with `has_sufficient_trend_history` (`0`/`1`)
  7. Honest missingness for CSAT/resolution in `customer_master_clean.csv`:
     - Leaves `avg_csat_score` and `avg_resolution_days` as `NaN` (N/A) instead of fake `0.0`,
       paired with `has_complaint_12m` and `has_csat_rating` (`0`/`1`).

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

    df = df.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)
    df["country"] = df["country"].astype(str).str.strip().str.lower().map(COUNTRY_MAP).fillna("France")
    df["preferred_channel"] = df["preferred_channel"].astype(str).str.strip().str.lower().map(CHANNEL_MAP).fillna("Mobile App")

    valid_age_mask = (df["age"] >= 18) & (df["age"] <= 95)
    median_age = int(round(df.loc[valid_age_mask, "age"].median()))
    df.loc[~valid_age_mask, "age"] = median_age
    df["tenure"] = np.minimum(df["tenure"], df["age"] - 18)

    df["balance"] = df["balance"].abs().round(2)
    df["email_missing_flag"] = df["email"].isna().astype(int)
    df["email"] = df["email"].fillna("unknown@missing.local")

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

    df = df.drop_duplicates(subset=["customer_id", "year_month"], keep="first").reset_index(drop=True)
    df["tx_total_amount"] = df["tx_total_amount"].abs()

    # Impute missing tx_total_amount strictly based on SUCCESSFUL transactions (tx_count - failed_tx_count)
    succ_tx = (df["tx_count"] - df["failed_tx_count"]).clip(lower=0)
    valid_tx = df[(succ_tx > 0) & (df["tx_total_amount"].notna())].copy()
    valid_succ = (valid_tx["tx_count"] - valid_tx["failed_tx_count"]).clip(lower=1)
    cust_ticket = (valid_tx["tx_total_amount"] / valid_succ).groupby(valid_tx["customer_id"]).median()
    global_ticket = float((valid_tx["tx_total_amount"] / valid_succ).median())

    miss_amt = df["tx_total_amount"].isna()
    zero_succ_miss = miss_amt & (succ_tx == 0)
    pos_succ_miss = miss_amt & (succ_tx > 0)
    df.loc[zero_succ_miss, "tx_total_amount"] = 0.0
    imputed_tickets = df.loc[pos_succ_miss, "customer_id"].map(cust_ticket).fillna(global_ticket)
    df.loc[pos_succ_miss, "tx_total_amount"] = (succ_tx[pos_succ_miss] * imputed_tickets).round(2)

    # Cap extreme login spikes (> 150 -> P99 of valid range)
    p99_login = float(df.loc[df["app_login_count"] <= 150, "app_login_count"].quantile(0.99))
    df.loc[df["app_login_count"] > 150, "app_login_count"] = p99_login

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
        "null_sat_resolved_before": int(df.loc[df["is_resolved"] == 1, "satisfaction_score"].isna().sum()),
        "null_sat_unresolved_before": int(df.loc[df["is_resolved"] == 0, "satisfaction_score"].isna().sum()),
        "null_res_before": int(df["resolution_days"].isna().sum()),
        "dirty_cat_before": int((~df["complaint_category"].isin(valid_cats)).sum()),
        "invalid_res_before": int(((df["resolution_days"] < 0) | (df["resolution_days"] > 35)).sum()),
        "res_min_before": float(df["resolution_days"].min()),
        "res_max_before": float(df["resolution_days"].max()),
    }

    df = df.drop_duplicates(subset=["ticket_id"], keep="first").reset_index(drop=True)
    df["complaint_category"] = (
        df["complaint_category"]
        .astype(str)
        .str.strip()
        .str.replace("_", " ", regex=False)
        .str.lower()
        .map(COMPLAINT_CAT_MAP)
        .fillna("App Bug")
    )

    # Fix negative / outlier resolution_days and enforce strict snapshot cutoff (<= 2025-12-31)
    days_to_snapshot = (SNAPSHOT_DATE - pd.to_datetime(df["complaint_date"])).dt.days
    neg_res = df["resolution_days"] < 0
    df.loc[neg_res, "resolution_days"] = df.loc[neg_res, "resolution_days"].abs()
    df["resolution_days"] = df["resolution_days"].clip(lower=0, upper=35)

    # Impute missing resolution_days with median by is_resolved, then cap by days_to_snapshot
    df["resolution_days"] = (
        df.groupby("is_resolved")["resolution_days"]
        .transform(lambda s: s.fillna(s.median()))
        .round()
        .astype(int)
    )
    df["resolution_days"] = np.minimum(df["resolution_days"], days_to_snapshot).astype(int)

    # CSAT: impute ONLY for resolved tickets (random survey non-response);
    # keep NaN for unresolved tickets (no post-resolution CSAT exists as of snapshot!)
    df["csat_missing_flag"] = df["satisfaction_score"].isna().astype(int)
    resolved_mask = df["is_resolved"] == 1
    med_resolved_csat = round(float(df.loc[resolved_mask, "satisfaction_score"].median()))
    df.loc[resolved_mask, "satisfaction_score"] = df.loc[resolved_mask, "satisfaction_score"].fillna(med_resolved_csat)
    df.loc[~resolved_mask, "satisfaction_score"] = np.nan

    stats.update(
        {
            "rows_after": len(df),
            "dups_after": int(df.duplicated(subset=["ticket_id"]).sum()),
            "null_sat_resolved_after": int(df.loc[df["is_resolved"] == 1, "satisfaction_score"].isna().sum()),
            "null_sat_unresolved_after_expected": int(df.loc[df["is_resolved"] == 0, "satisfaction_score"].isna().sum()),
            "null_res_after": int(df["resolution_days"].isna().sum()),
            "dirty_cat_after": int((~df["complaint_category"].isin(valid_cats)).sum()),
            "invalid_res_after": int(((df["resolution_days"] < 0) | (df["resolution_days"] > 35)).sum()),
            "res_min_after": int(df["resolution_days"].min()),
            "res_max_after": int(df["resolution_days"].max()),
        }
    )
    return df, stats


def _series_ols_slope_and_cv(y: np.ndarray) -> tuple[float, float]:
    """Compute normalized OLS slope and CV for series with >= 3 full months."""
    n = len(y)
    if n < 3:
        return np.nan, np.nan
    mean_y = float(y.mean())
    if mean_y <= 1e-6:
        return 0.0, 0.0
    x = np.arange(n, dtype=float)
    x_c = x - x.mean()
    denom = float(np.dot(x_c, x_c))
    slope = float(np.dot(x_c, y - mean_y) / denom) if denom > 1e-9 else 0.0
    return round(slope / mean_y, 4), round(float(y.std(ddof=0) / mean_y), 4)


def build_customer_master(
    cust_df: pd.DataFrame, mon_df: pd.DataFrame, comp_df: pd.DataFrame
) -> pd.DataFrame:
    master = cust_df.copy()
    master["recency_days"] = (SNAPSHOT_DATE - pd.to_datetime(master["last_tx_date"])).dt.days

    mon_sorted = mon_df.sort_values(["customer_id", "year_month"]).copy()
    mon_sorted["successful_tx_count"] = (mon_sorted["tx_count"] - mon_sorted["failed_tx_count"]).clip(lower=0)

    # Identify partial opening months (account opened in 2025 on day > 1)
    open_dt_series = pd.to_datetime(cust_df.set_index("customer_id")["account_open_date"])
    partial_open_ym = (
        open_dt_series[(open_dt_series.dt.year == 2025) & (open_dt_series.dt.day > 1)]
        .dt.strftime("%Y-%m")
        .to_dict()
    )
    mon_sorted["is_partial_open_month"] = mon_sorted["year_month"] == mon_sorted["customer_id"].map(partial_open_ym)

    mon_agg = (
        mon_sorted.groupby("customer_id")
        .agg(
            active_months_2025=("year_month", "count"),
            tx_count_12m=("tx_count", "sum"),
            successful_tx_12m=("successful_tx_count", "sum"),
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

    # Full-month OLS slopes (strictly excluding partial opening month!)
    full_mon = mon_sorted[~mon_sorted["is_partial_open_month"]]
    trend_rows = []
    for cid, grp in full_mon.groupby("customer_id", sort=False):
        k_full = len(grp)
        tx_slope, tx_cv = _series_ols_slope_and_cv(grp["tx_count"].to_numpy(dtype=float))
        lg_slope, _ = _series_ols_slope_and_cv(grp["app_login_count"].to_numpy(dtype=float))
        trend_rows.append((cid, k_full, int(k_full >= 3), tx_slope, lg_slope, tx_cv))

    ols_df = pd.DataFrame(
        trend_rows,
        columns=[
            "customer_id",
            "full_active_months_2025",
            "has_sufficient_trend_history",
            "tx_trend_slope_12m",
            "login_trend_slope_12m",
            "tx_cv_12m",
        ],
    )

    # Half-year (H2 vs H1) & Quarter (Q4 vs Q3) ratios on full months
    full_mon = full_mon.copy()
    full_mon["m_num"] = full_mon["year_month"].str[-2:].astype(int)
    h1 = full_mon[full_mon["m_num"] <= 6].groupby("customer_id")["tx_count"].mean().rename("tx_avg_h1")
    h2 = full_mon[full_mon["m_num"] >= 7].groupby("customer_id")["tx_count"].mean().rename("tx_avg_h2")
    q3 = full_mon[full_mon["m_num"].isin([7, 8, 9])].groupby("customer_id")["tx_count"].mean().rename("tx_avg_q3")
    q4 = full_mon[full_mon["m_num"].isin([10, 11, 12])].groupby("customer_id")["tx_count"].mean().rename("tx_avg_q4")

    period_df = pd.concat([h1, h2, q3, q4], axis=1).reset_index()
    period_df["tx_h2_vs_h1_ratio"] = np.where(
        period_df["tx_avg_h1"].notna() & period_df["tx_avg_h2"].notna(),
        ((period_df["tx_avg_h2"] + 1.0) / (period_df["tx_avg_h1"] + 1.0)).round(3),
        np.nan,
    )
    period_df["tx_q4_vs_q3_ratio"] = np.where(
        period_df["tx_avg_q3"].notna() & period_df["tx_avg_q4"].notna(),
        ((period_df["tx_avg_q4"] + 1.0) / (period_df["tx_avg_q3"] + 1.0)).round(3),
        np.nan,
    )

    # Complaint aggregates: leave avg_csat_score & avg_resolution_days as NaN (N/A) when absent!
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

    master["full_active_months_2025"] = master["full_active_months_2025"].fillna(0).astype(int)
    master["has_sufficient_trend_history"] = master["has_sufficient_trend_history"].fillna(0).astype(int)
    master["complaints_12m"] = master["complaints_12m"].fillna(0).astype(int)
    master["unresolved_complaints_12m"] = master["unresolved_complaints_12m"].fillna(0).astype(int)
    master["has_complaint_12m"] = (master["complaints_12m"] > 0).astype(int)
    master["has_csat_rating"] = master["avg_csat_score"].notna().astype(int)
    master["avg_resolution_days"] = master["avg_resolution_days"].round(2)
    master["avg_csat_score"] = master["avg_csat_score"].round(2)

    master["tx_amount_12m"] = master["tx_amount_12m"].round(2)
    master["avg_monthly_tx_2025"] = master["avg_monthly_tx_2025"].round(2)
    master["avg_monthly_logins_2025"] = master["avg_monthly_logins_2025"].round(2)
    master["mobile_tx_share"] = np.where(
        master["tx_count_12m"] > 0, (master["mobile_tx_12m"] / master["tx_count_12m"]).round(3), 0.0
    )
    master["failed_tx_rate"] = np.where(
        master["tx_count_12m"] > 0, (master["failed_tx_12m"] / master["tx_count_12m"]).round(4), 0.0
    )
    return master


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading raw synthetic tables from data/raw/ ...")
    cust_raw = pd.read_csv(RAW_DIR / "customers_raw.csv")
    mon_raw = pd.read_csv(RAW_DIR / "monthly_behavior_raw.csv")
    comp_raw = pd.read_csv(RAW_DIR / "customer_complaints_raw.csv")

    print("[2/4] Cleaning tables & verifying causal/temporal invariants ...")
    cust_clean, c_stats = clean_customers(cust_raw)
    mon_clean, m_stats = clean_monthly_behavior(mon_raw)
    comp_clean, t_stats = clean_complaints(comp_raw)

    # Strict invariants
    open_ym = dict(zip(cust_clean["customer_id"], cust_clean["account_open_date"].str[:7]))
    open_dt = dict(zip(cust_clean["customer_id"], cust_clean["account_open_date"]))
    assert (mon_clean["year_month"] >= mon_clean["customer_id"].map(open_ym)).all(), "Pre-open monthly row!"
    assert (cust_clean["last_tx_date"] >= cust_clean["account_open_date"]).all(), "Pre-open last_tx_date!"
    assert (comp_clean["complaint_date"] >= comp_clean["customer_id"].map(open_dt)).all(), "Pre-open complaint!"

    # Zero post-snapshot resolution leakage
    res_only = comp_clean[comp_clean["is_resolved"] == 1]
    res_end = pd.to_datetime(res_only["complaint_date"]) + pd.to_timedelta(res_only["resolution_days"], unit="D")
    assert (res_end <= SNAPSHOT_DATE).all(), "Post-snapshot resolution leakage!"

    # Successful-only spend check
    zero_succ = (mon_clean["tx_count"] - mon_clean["failed_tx_count"]) == 0
    assert (mon_clean.loc[zero_succ, "tx_total_amount"] == 0.0).all(), "Failed tx included in tx_total_amount!"
    print("      Temporal, snapshot-cutoff, and successful-only spend checks: PASS.")

    print("[3/4] Building 10,000-row customer_master_clean.csv (unbiased OLS + honest N/A CSAT) ...")
    master_clean = build_customer_master(cust_clean, mon_clean, comp_clean)

    # Verify honest N/A semantics in master
    assert master_clean.loc[master_clean["has_csat_rating"] == 0, "avg_csat_score"].isna().all()
    assert master_clean.loc[master_clean["has_csat_rating"] == 1, "avg_csat_score"].min() >= 1.0
    assert master_clean.loc[master_clean["has_sufficient_trend_history"] == 0, "tx_trend_slope_12m"].isna().all()

    print("[4/4] Saving processed CSVs ...")
    for name, df in [
        ("customers_clean.csv", cust_clean),
        ("monthly_behavior_clean.csv", mon_clean),
        ("customer_complaints_clean.csv", comp_clean),
        ("customer_master_clean.csv", master_clean),
    ]:
        out_path = PROCESSED_DIR / name
        df.to_csv(out_path, index=False)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"  - {name:30s} | {len(df):>7,} rows x {df.shape[1]:>2} cols | {size_mb:.2f} MB")

    print("\n=== Cleaning Audit Summary (JSON) ===")
    print(json.dumps({"customers": c_stats, "monthly_behavior": m_stats, "complaints": t_stats}, indent=2))


if __name__ == "__main__":
    main()
