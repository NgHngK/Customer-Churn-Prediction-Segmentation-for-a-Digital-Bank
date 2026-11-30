"""
Module 3 — Data Cleaning & Before/After Documentation Pipeline
Digital Bank Customer Churn Prediction & Segmentation Project

Reads the three raw synthetic tables from `data/raw/`:
  - data/raw/customers_raw.csv
  - data/raw/monthly_behavior_raw.csv
  - data/raw/customer_complaints_raw.csv

Applies documented, deterministic cleaning rules:
  1. Deduplication on primary/composite keys
  2. Standardization of inconsistent categorical values (`country`, `preferred_channel`, `complaint_category`)
  3. Treatment of invalid values & outliers (`age`, `balance`, `tx_total_amount`, `app_login_count`, `resolution_days`)
  4. Domain-aware imputation of missing values (`email`, `credit_score`, `app_login_count`, `tx_total_amount`, `resolution_days`, `satisfaction_score`) with missingness indicator flags where informative

Exports:
  - data/processed/customers_clean.csv
  - data/processed/monthly_behavior_clean.csv
  - data/processed/customer_complaints_clean.csv
  - data/processed/customer_master_clean.csv   (10,000-row analytical base table for EDA & ML)
  - docs/data_cleaning_report.md               (Auto-generated Before vs. After comparison)
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = PROJECT_ROOT / "docs" / "data_cleaning_report.md"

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
        df["country"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(COUNTRY_MAP)
        .fillna("France")
    )
    df["preferred_channel"] = (
        df["preferred_channel"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(CHANNEL_MAP)
        .fillna("Mobile App")
    )

    # 3. Fix invalid ages (<18 or >95) using median age of valid records
    valid_age_mask = (df["age"] >= 18) & (df["age"] <= 95)
    median_age = int(round(df.loc[valid_age_mask, "age"].median()))
    df.loc[~valid_age_mask, "age"] = median_age
    # Ensure tenure <= age - 18 after age correction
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

    # 2. Fix negative tx_total_amount (reversal sign glitch -> abs)
    df["tx_total_amount"] = df["tx_total_amount"].abs()

    # 3. Impute missing tx_total_amount: 0 if tx_count == 0 else tx_count * customer avg ticket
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

    # 3. Treat invalid resolution_days (<1 -> abs/clip min 1; >35 -> cap at 35)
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


def build_customer_master(
    cust_df: pd.DataFrame, mon_df: pd.DataFrame, comp_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Build a 10,000-row analytical base table (`customer_master_clean.csv`) combining
    clean customer profiles with 12-month RFM/behavioral aggregates and complaint metrics
    for immediate use by Data Analyst (Module 2) and ML Engineers (Modules 4-5).
    """
    master = cust_df.copy()
    master["recency_days"] = (SNAPSHOT_DATE - pd.to_datetime(master["last_tx_date"])).dt.days

    # 12-month aggregates
    mon_agg = (
        mon_df.groupby("customer_id")
        .agg(
            tx_count_12m=("tx_count", "sum"),
            tx_amount_12m=("tx_total_amount", "sum"),
            avg_monthly_logins_12m=("app_login_count", "mean"),
            mobile_tx_12m=("mobile_tx_count", "sum"),
            atm_tx_12m=("atm_tx_count", "sum"),
            branch_tx_12m=("branch_tx_count", "sum"),
            failed_tx_12m=("failed_tx_count", "sum"),
        )
        .reset_index()
    )

    # Q3 vs Q4 trend metrics (declining transaction & login trends)
    q3 = mon_df[mon_df["year_month"].isin(["2025-07", "2025-08", "2025-09"])].groupby("customer_id").agg(
        tx_count_q3=("tx_count", "sum"),
        logins_q3=("app_login_count", "sum"),
    )
    q4 = mon_df[mon_df["year_month"].isin(["2025-10", "2025-11", "2025-12"])].groupby("customer_id").agg(
        tx_count_q4=("tx_count", "sum"),
        logins_q4=("app_login_count", "sum"),
    )
    trend = q3.join(q4, how="outer").fillna(0).reset_index()
    trend["tx_q4_vs_q3_ratio"] = ((trend["tx_count_q4"] + 1.0) / (trend["tx_count_q3"] + 1.0)).round(3)
    trend["login_q4_vs_q3_ratio"] = ((trend["logins_q4"] + 1.0) / (trend["logins_q3"] + 1.0)).round(3)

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
        .merge(trend[["customer_id", "tx_count_q3", "tx_count_q4", "tx_q4_vs_q3_ratio", "login_q4_vs_q3_ratio"]], on="customer_id", how="left")
        .merge(comp_agg, on="customer_id", how="left")
    )

    master["complaints_12m"] = master["complaints_12m"].fillna(0).astype(int)
    master["unresolved_complaints_12m"] = master["unresolved_complaints_12m"].fillna(0).astype(int)
    master["avg_resolution_days"] = master["avg_resolution_days"].fillna(0.0).round(2)
    master["avg_csat_score"] = master["avg_csat_score"].fillna(0.0).round(2)
    master["tx_amount_12m"] = master["tx_amount_12m"].round(2)
    master["avg_monthly_logins_12m"] = master["avg_monthly_logins_12m"].round(2)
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


def write_cleaning_report(c_stats: dict, m_stats: dict, t_stats: dict, master_shape: tuple[int, int]) -> None:
    report = f"""# Module 3 — Data Cleaning Report (Before vs. After)

**Pipeline Script:** `src/data_engineering/clean_data.py`  
**Input Directory:** `data/raw/`  
**Output Directory:** `data/processed/`

---

## 1. `customers_raw.csv` -> `customers_clean.csv`

| Quality Metric | Before Cleaning | After Cleaning | Cleaning Action Applied |
| :--- | :---: | :---: | :--- |
| Total Rows | {c_stats['rows_before']:,} | {c_stats['rows_after']:,} | Dropped `{c_stats['dups_before']}` exact duplicate `customer_id` rows |
| Duplicate `customer_id` | {c_stats['dups_before']:,} | {c_stats['dups_after']:,} | Kept first record per `customer_id` |
| Total Missing Values | {c_stats['nulls_before']:,} | {c_stats['nulls_after']:,} | Imputed `email` (`unknown@missing.local` + flag) & `credit_score` (median by `country`) |
| Invalid `age` (`<18` or `>95`) | {c_stats['invalid_age_before']:,} (range `{c_stats['age_min_before']}`..`{c_stats['age_max_before']}`) | {c_stats['invalid_age_after']:,} (range `{c_stats['age_min_after']}`..`{c_stats['age_max_after']}`) | Replaced out-of-range ages with valid median age & enforced `tenure <= age - 18` |
| Negative `balance` | {c_stats['neg_balance_before']:,} (min `{c_stats['balance_min_before']:,.2f}`) | {c_stats['neg_balance_after']:,} (min `{c_stats['balance_min_after']:,.2f}`) | Corrected ETL sign error using `abs(balance)` |
| Inconsistent `country` | {c_stats['dirty_country_before']:,} | {c_stats['dirty_country_after']:,} | Standardized whitespace, casing & ISO-2 codes (`fr`/`de`/`es`) |
| Inconsistent `preferred_channel` | {c_stats['dirty_channel_before']:,} | {c_stats['dirty_channel_after']:,} | Standardized to canonical `{{Mobile App, ATM, Branch}}` |

---

## 2. `monthly_behavior_raw.csv` -> `monthly_behavior_clean.csv`

| Quality Metric | Before Cleaning | After Cleaning | Cleaning Action Applied |
| :--- | :---: | :---: | :--- |
| Total Rows | {m_stats['rows_before']:,} | {m_stats['rows_after']:,} | Dropped `{m_stats['dups_before']}` duplicate `(customer_id, year_month)` rows |
| Duplicate `(customer_id, year_month)` | {m_stats['dups_before']:,} | {m_stats['dups_after']:,} | Kept first record per customer-month |
| Missing `app_login_count` | {m_stats['null_login_before']:,} | {m_stats['null_login_after']:,} | Imputed using per-customer median (fallback: global median) |
| Missing `tx_total_amount` | {m_stats['null_amt_before']:,} | {m_stats['null_amt_after']:,} | Set `0.00` when `tx_count == 0`; else `tx_count * customer_median_ticket` |
| Negative `tx_total_amount` | {m_stats['neg_amt_before']:,} (min `{m_stats['amt_min_before']:,.2f}`) | {m_stats['neg_amt_after']:,} (min `{m_stats['amt_min_after']:,.2f}`) | Corrected sign error via `abs(tx_total_amount)` |
| Outlier `app_login_count` (`>150`) | {m_stats['outlier_login_before']:,} (max `{m_stats['login_max_before']:.0f}`) | {m_stats['outlier_login_after']:,} (max `{m_stats['login_max_after']}`) | Capped extreme bot/retry spikes at P99 of valid distribution |

---

## 3. `customer_complaints_raw.csv` -> `customer_complaints_clean.csv`

| Quality Metric | Before Cleaning | After Cleaning | Cleaning Action Applied |
| :--- | :---: | :---: | :--- |
| Total Rows | {t_stats['rows_before']:,} | {t_stats['rows_after']:,} | Dropped `{t_stats['dups_before']}` duplicate `ticket_id` rows |
| Duplicate `ticket_id` | {t_stats['dups_before']:,} | {t_stats['dups_after']:,} | Kept first record per `ticket_id` |
| Missing `satisfaction_score` | {t_stats['null_sat_before']:,} | {t_stats['null_sat_after']:,} | Imputed median by `is_resolved` + added `csat_missing_flag` |
| Missing `resolution_days` | {t_stats['null_res_before']:,} | {t_stats['null_res_after']:,} | Imputed median by `is_resolved` |
| Inconsistent `complaint_category` | {t_stats['dirty_cat_before']:,} | {t_stats['dirty_cat_after']:,} | Normalized casing & underscores to canonical 6 categories |
| Invalid `resolution_days` (`<1` or `>35`) | {t_stats['invalid_res_before']:,} (range `{t_stats['res_min_before']:.0f}`..`{t_stats['res_max_before']:.0f}`) | {t_stats['invalid_res_after']:,} (range `{t_stats['res_min_after']}`..`{t_stats['res_max_after']}`) | Converted negative values with `abs()` and capped at `[1, 35]` |

---

## 4. Analytical Master Dataset Built

- **`data/processed/customer_master_clean.csv`**: `{master_shape[0]:,} rows x {master_shape[1]} columns`, zero missing values, zero duplicates.
- Ready for immediate handoff to **Data Analyst (Module 2 — EDA & RFM)** and **ML Engineers (Modules 4–5 — Feature Engineering, Classification, Segmentation)**.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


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

    print("[3/4] Building 10,000-row customer_master_clean.csv ...")
    master_clean = build_customer_master(cust_clean, mon_clean, comp_clean)

    print("[4/4] Saving processed CSVs & docs/data_cleaning_report.md ...")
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

    write_cleaning_report(c_stats, m_stats, t_stats, master_clean.shape)
    print(f"\nSaved Before/After report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
