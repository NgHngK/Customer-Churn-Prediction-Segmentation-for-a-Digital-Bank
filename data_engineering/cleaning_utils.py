"""
Module 3 — Data Cleaning & Analytical Base Table Pipeline (v4 — Full Financial & Causal)
Digital Bank Customer Churn Prediction & Segmentation Project

Legacy standalone workflow (not used by this package) originally reads three raw synthetic tables:
  - data/kaggle/customers_raw.csv
  - data/kaggle/monthly_behavior_raw.csv
  - data/kaggle/customer_complaints_raw.csv

Key Rules (v4):
  1. Deduplication, categorical standardization, age/balance/spend/login cleaning.
  2. Strict separation of `resolution_days` (resolved only) vs. `pending_days` (open only)
     in `customer_complaints_clean.csv`, with snapshot cutoff `<= 2025-12-31`.
  3. Verifies exact recursive monthly balance accounting (`prev_bal + inflow - outflow == ending_balance`)
     and exact sync between `customer_profile_clean.balance` and `2025-12` `ending_balance`.
  4. Verifies `last_tx_date` matches latest month with `successful_tx_count > 0` (0 mismatches).
  5. Builds `final_merged.csv` with `balance_trend_slope_12m`, `net_cashflow_12m`,
     `avg_pending_days`, unbiased full-month OLS slopes, and honest N/A CSAT + flags.

Exports:
  - data/processed/customer_profile_clean.csv
  - data/processed/monthly_behavior_clean.csv
  - data/processed/customer_complaints_clean.csv
  - data/processed/final_merged.csv
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
    imputed_amt = (succ_tx[pos_succ_miss] * imputed_tickets).round(2)
    # Never let imputed tx_total_amount exceed actual monthly_outflow
    df.loc[pos_succ_miss, "tx_total_amount"] = np.minimum(imputed_amt, df.loc[pos_succ_miss, "monthly_outflow"]).round(2)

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


def clean_complaints(raw_df: pd.DataFrame, max_resolution_days: int = 35) -> tuple[pd.DataFrame, dict]:
    df = raw_df.copy()
    valid_cats = set(COMPLAINT_CAT_MAP.values())
    res_raw = df["is_resolved"] == 1
    stats: dict = {
        "rows_before": len(df),
        "dups_before": int(df.duplicated(subset=["ticket_id"]).sum()),
        "null_sat_resolved_before": int(df.loc[res_raw, "satisfaction_score"].isna().sum()),
        "null_res_resolved_before": int(df.loc[res_raw, "resolution_days"].isna().sum()),
        "dirty_cat_before": int((~df["complaint_category"].isin(valid_cats)).sum()),
        "invalid_res_before": int(((df.loc[res_raw, "resolution_days"] < 0) | (df.loc[res_raw, "resolution_days"] > max_resolution_days)).sum()),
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

    days_to_snapshot = (SNAPSHOT_DATE - pd.to_datetime(df["complaint_date"])).dt.days
    resolved_mask = df["is_resolved"] == 1
    open_mask = ~resolved_mask

    # Clean resolution_days strictly for RESOLVED tickets; leave NaN for OPEN tickets
    neg_res = resolved_mask & (df["resolution_days"] < 0)
    df.loc[neg_res, "resolution_days"] = df.loc[neg_res, "resolution_days"].abs()
    df.loc[resolved_mask, "resolution_days"] = df.loc[resolved_mask, "resolution_days"].clip(lower=0, upper=max_resolution_days)
    med_res = round(float(df.loc[resolved_mask, "resolution_days"].median()))
    df.loc[resolved_mask, "resolution_days"] = df.loc[resolved_mask, "resolution_days"].fillna(med_res)
    df.loc[resolved_mask, "resolution_days"] = np.minimum(
        df.loc[resolved_mask, "resolution_days"], days_to_snapshot[resolved_mask]
    )
    df.loc[open_mask, "resolution_days"] = np.nan

    # Clean pending_days strictly for OPEN tickets; leave NaN for RESOLVED tickets
    df.loc[open_mask, "pending_days"] = days_to_snapshot[open_mask].astype(float)
    df.loc[resolved_mask, "pending_days"] = np.nan

    # CSAT: impute ONLY for resolved tickets; leave NaN for open tickets
    df["csat_missing_flag"] = df["satisfaction_score"].isna().astype(int)
    med_resolved_csat = round(float(df.loc[resolved_mask, "satisfaction_score"].median()))
    df.loc[resolved_mask, "satisfaction_score"] = df.loc[resolved_mask, "satisfaction_score"].fillna(med_resolved_csat)
    df.loc[open_mask, "satisfaction_score"] = np.nan

    stats.update(
        {
            "rows_after": len(df),
            "dups_after": int(df.duplicated(subset=["ticket_id"]).sum()),
            "null_sat_resolved_after": int(df.loc[resolved_mask, "satisfaction_score"].isna().sum()),
            "null_res_resolved_after": int(df.loc[resolved_mask, "resolution_days"].isna().sum()),
            "open_tickets_expected_nan_res_and_csat": int(open_mask.sum()),
            "dirty_cat_after": int((~df["complaint_category"].isin(valid_cats)).sum()),
            "invalid_res_after": int(((df.loc[resolved_mask, "resolution_days"] < 0) | (df.loc[resolved_mask, "resolution_days"] > max_resolution_days)).sum()),
        }
    )
    return df, stats


def _series_ols_slope_and_cv(y: np.ndarray) -> tuple[float, float]:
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
            total_inflow_12m=("monthly_inflow", "sum"),
            total_outflow_12m=("monthly_outflow", "sum"),
        )
        .reset_index()
    )
    mon_agg["net_cashflow_12m"] = (mon_agg["total_inflow_12m"] - mon_agg["total_outflow_12m"]).round(2)
    mon_agg = mon_agg.drop(columns=["total_inflow_12m", "total_outflow_12m"])

    # Full-month OLS slopes (tx, login, balance) strictly excluding partial opening month
    full_mon = mon_sorted[~mon_sorted["is_partial_open_month"]]
    trend_rows = []

    for cid, grp in full_mon.groupby("customer_id", sort=False):
        k_full = len(grp)
        tx_slope, tx_cv = _series_ols_slope_and_cv(grp["tx_count"].to_numpy(dtype=float))
        lg_slope, _ = _series_ols_slope_and_cv(grp["app_login_count"].to_numpy(dtype=float))
        bal_slope, _ = _series_ols_slope_and_cv(grp["ending_balance"].to_numpy(dtype=float))
        trend_rows.append((cid, k_full, int(k_full >= 3), tx_slope, lg_slope, bal_slope, tx_cv))

    ols_df = pd.DataFrame(
        trend_rows,
        columns=[
            "customer_id",
            "full_active_months_2025",
            "has_sufficient_trend_history",
            "tx_trend_slope_12m",
            "login_trend_slope_12m",
            "balance_trend_slope_12m",
            "tx_cv_12m",
        ],
    )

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

    comp_agg = (
        comp_df.groupby("customer_id")
        .agg(
            complaints_12m=("ticket_id", "count"),
            unresolved_complaints_12m=("is_resolved", lambda s: int((s == 0).sum())),
            avg_resolution_days=("resolution_days", "mean"),
            avg_pending_days=("pending_days", "mean"),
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
    master["avg_pending_days"] = master["avg_pending_days"].round(2)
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


def legacy_standalone_main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading raw synthetic tables from data/kaggle/ ...")
    cust_raw = pd.read_csv(RAW_DIR / "customers_raw.csv")
    mon_raw = pd.read_csv(RAW_DIR / "monthly_behavior_raw.csv")
    comp_raw = pd.read_csv(RAW_DIR / "customer_complaints_raw.csv")

    print("[2/4] Cleaning tables & verifying v4 financial/causal invariants ...")
    cust_clean, c_stats = clean_customers(cust_raw)
    mon_clean, m_stats = clean_monthly_behavior(mon_raw)
    comp_clean, t_stats = clean_complaints(comp_raw)

    # 1) Exact sync: customer_profile_clean.balance == 2025-12 ending_balance
    dec_bal = mon_clean[mon_clean["year_month"] == "2025-12"].set_index("customer_id")["ending_balance"]
    assert np.allclose(cust_clean.set_index("customer_id")["balance"], dec_bal.reindex(cust_clean["customer_id"])), "Balance mismatch!"

    # 2) Exact recursive balance accounting & tx_total_amount <= monthly_outflow
    assert (mon_clean["tx_total_amount"] <= mon_clean["monthly_outflow"] + 1e-6).all(), "tx_total_amount exceeds monthly_outflow!"
    mon_s = mon_clean.sort_values(["customer_id", "year_month"])
    prev_bal = mon_s.groupby("customer_id")["ending_balance"].shift(1)
    same_cust = prev_bal.notna()
    calc_end = prev_bal[same_cust] + mon_s.loc[same_cust, "monthly_inflow"] - mon_s.loc[same_cust, "monthly_outflow"]
    assert np.allclose(calc_end, mon_s.loc[same_cust, "ending_balance"], atol=0.02), "Recursive balance equation failed!"

    # 3) Strict successful-only last_tx_date consistency (0 mismatches)
    succ = mon_clean["tx_count"] - mon_clean["failed_tx_count"]
    last_succ_ym = mon_clean[succ > 0].groupby("customer_id")["year_month"].max()
    cust_last_ym = cust_clean.set_index("customer_id")["last_tx_date"].str[:7]
    assert (last_succ_ym == cust_last_ym.loc[last_succ_ym.index]).all(), "last_tx_date mismatch with successful tx!"

    # 4) Strict separation of resolution_days vs pending_days + snapshot cutoff
    assert comp_clean.loc[comp_clean["is_resolved"] == 0, "resolution_days"].isna().all()
    assert comp_clean.loc[comp_clean["is_resolved"] == 1, "pending_days"].isna().all()
    assert comp_clean.loc[comp_clean["is_resolved"] == 0, "pending_days"].notna().all()
    res_only = comp_clean[comp_clean["is_resolved"] == 1]
    res_end = pd.to_datetime(res_only["complaint_date"]) + pd.to_timedelta(res_only["resolution_days"], unit="D")
    assert (res_end <= SNAPSHOT_DATE).all(), "Post-snapshot resolution leakage!"
    print("      All v4 accounting, balance sync, successful last_tx_date, and pending_days checks: PASS.")

    print("[3/4] Building 10,000-row final_merged.csv ...")
    master_clean = build_customer_master(cust_clean, mon_clean, comp_clean)

    print("[4/4] Saving processed CSVs ...")
    for name, df in [
        ("customer_profile_clean.csv", cust_clean),
        ("monthly_behavior_clean.csv", mon_clean),
        ("customer_complaints_clean.csv", comp_clean),
        ("final_merged.csv", master_clean),
    ]:
        out_path = PROCESSED_DIR / name
        df.to_csv(out_path, index=False)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"  - {name:30s} | {len(df):>7,} rows x {df.shape[1]:>2} cols | {size_mb:.2f} MB")

    print("\n=== Cleaning Audit Summary (JSON) ===")
    print(json.dumps({"customers": c_stats, "monthly_behavior": m_stats, "complaints": t_stats}, indent=2))


if __name__ == "__main__":
    raise SystemExit("Utility module. Run clean_and_merge.py instead.")
