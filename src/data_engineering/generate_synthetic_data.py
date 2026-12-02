"""
Module 1 — Standalone Synthetic Digital Bank Data Generator (v3 — Causal & Leakage-Free)
Digital Bank Customer Churn Prediction & Segmentation Project

Generates a self-contained synthetic banking dataset across France, Germany, and Spain
for observation year 2025 (snapshot date: 2025-12-31), with zero external CSV dependency:
  1. data/raw/customers_raw.csv            (10,000 customers + ~0.5% raw duplicates)
  2. data/raw/monthly_behavior_raw.csv     (Active customer-months in 2025 + ~0.4% raw duplicates)
  3. data/raw/customer_complaints_raw.csv  (Causal monthly tickets + ~0.8% raw duplicates)

Key Domain, Causal & Anti-Leakage Guarantees (v3):
  1. Realistic EU Tiered Salaries (3-tier Low/Mid/High mixture calibrated to Eurostat).
  2. Dependent Product Ownership (`products_number` in 1..4) driven by salary, tenure, age.
  3. Country-Specific 12-Month Seasonality (France, Germany, Spain).
  4. Successful-Only Transaction Volume:
     - `tx_total_amount` is computed strictly from `successful_tx_count = tx_count - failed_tx_count`
       so failed transactions never inflate RFM Monetary volume.
  5. Month-by-Month Causal Complaints & Zero Post-Snapshot Leakage:
     - Complaints in month `m` are generated ONLY from dissatisfaction + `failed_tx_count` in
       month `m` and `m-1` (cause always precedes or coincides with effect).
     - Strict snapshot cutoff (`2025-12-31`): any ticket whose `complaint_date + resolution_days`
       would exceed `2025-12-31` is marked `is_resolved = 0` (still open as of snapshot),
       with `resolution_days = (2025-12-31 - complaint_date).days` and `satisfaction_score = NaN`.
  6. Unbiased Full-Year OLS Trend Slopes:
     - Excludes partial opening months (`account_open_date.year == 2025` & `day > 1`) from OLS
       regression so late-month account openings do not create artificial upward slopes.
  7. Monotonic Product Stickiness in Forward Q1-2026 Churn Model.
"""

from __future__ import annotations

import os
import re
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
N_CUSTOMERS = 10_000
SNAPSHOT_DATE = date(2025, 12, 31)
MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

# Distinct country-specific 12-month retail banking seasonality curves
COUNTRY_SEASONALITY = {
    "France": np.array(
        [1.06, 0.91, 0.98, 0.99, 1.00, 1.00, 1.03, 1.06, 1.00, 0.91, 0.95, 1.09],
        dtype=float,
    ),
    "Germany": np.array(
        [0.92, 0.88, 1.01, 1.06, 1.02, 1.01, 1.02, 0.96, 0.95, 0.98, 1.07, 1.16],
        dtype=float,
    ),
    "Spain": np.array(
        [1.06, 0.89, 0.95, 1.05, 0.98, 1.00, 1.09, 1.08, 0.88, 0.90, 0.96, 1.10],
        dtype=float,
    ),
}

# Realistic 3-tier annual gross salary parameters (EUR, Eurostat-aligned)
SALARY_PARAMS = {
    "Germany": {
        "probs": [0.30, 0.50, 0.20],
        "means": [29_000.0, 48_000.0, 88_000.0],
        "sigmas": [0.16, 0.17, 0.24],
        "min": 18_000.0,
        "max": 165_000.0,
    },
    "France": {
        "probs": [0.30, 0.50, 0.20],
        "means": [24_500.0, 41_000.0, 76_000.0],
        "sigmas": [0.16, 0.17, 0.24],
        "min": 16_000.0,
        "max": 145_000.0,
    },
    "Spain": {
        "probs": [0.32, 0.50, 0.18],
        "means": [19_000.0, 31_000.0, 59_000.0],
        "sigmas": [0.16, 0.17, 0.24],
        "min": 13_500.0,
        "max": 115_000.0,
    },
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

COUNTRIES = np.array(["France", "Germany", "Spain"])
COUNTRY_PROBS = np.array([0.50, 0.25, 0.25])

EMAIL_DOMAINS = {
    "France": ["gmail.com", "orange.fr", "free.fr", "outlook.fr", "laposte.net"],
    "Germany": ["gmail.com", "gmx.de", "web.de", "t-online.de", "outlook.de"],
    "Spain": ["gmail.com", "hotmail.es", "outlook.es", "telefonica.es", "yahoo.es"],
}

COMPLAINT_CATEGORIES = [
    "App Bug",
    "Fee Dispute",
    "Card Issue",
    "Transfer Delay",
    "Account Access",
    "Product Terms",
]

SUPPORT_CHANNELS = ["In-App Chat", "Phone", "Email", "Branch"]


def _slugify(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", ".", ascii_only.lower()).strip(".")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _sample_tiered_salaries(
    countries: np.ndarray, ages: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    n = len(countries)
    salaries = np.zeros(n, dtype=float)
    age_mult = 0.84 + 0.26 * np.exp(-((ages - 46.0) / 16.0) ** 2) - 0.10 * (ages > 65)

    for c_name, cfg in SALARY_PARAMS.items():
        mask = countries == c_name
        cnt = int(mask.sum())
        tier_idx = rng.choice([0, 1, 2], size=cnt, p=cfg["probs"])

        raw_sal = np.zeros(cnt, dtype=float)
        for t_i in range(3):
            t_mask = tier_idx == t_i
            if t_mask.any():
                mu = np.log(cfg["means"][t_i]) - 0.5 * (cfg["sigmas"][t_i] ** 2)
                raw_sal[t_mask] = rng.lognormal(mean=mu, sigma=cfg["sigmas"][t_i], size=int(t_mask.sum()))

        salaries[mask] = np.round(np.clip(raw_sal * age_mult[mask], cfg["min"], cfg["max"]), 2)
    return salaries


def generate_customers_base(
    n: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[date]]:
    customer_ids = np.array([f"CUST-{100001 + i:06d}" for i in range(n)])
    countries = rng.choice(COUNTRIES, size=n, p=COUNTRY_PROBS)
    genders = rng.choice(["Male", "Female"], size=n, p=[0.52, 0.48])

    age = np.clip(np.round(rng.normal(39.0, 11.5, size=n)), 18, 85).astype(int)
    raw_tenure = rng.integers(0, 11, size=n)
    tenure = np.minimum(raw_tenure, age - 18)

    estimated_salary = _sample_tiered_salaries(countries, age, rng)
    log_sal_z = (np.log(estimated_salary) - np.log(estimated_salary).mean()) / np.log(estimated_salary).std()

    cs_mean = 625.0 + 0.70 * (age - 39.0) + 4.0 * tenure + 28.0 * log_sal_z
    credit_score = np.clip(np.round(cs_mean + rng.normal(0.0, 78.0, size=n)), 350, 850).astype(int)

    # Dependent products_number (1-4) driven by salary, tenure, age
    prod_score = (
        0.65 * log_sal_z
        + 0.18 * (tenure - 4.5)
        + 0.015 * (age - 39.0)
        + rng.normal(0.0, 0.85, size=n)
    )
    products_number = np.digitize(prod_score, bins=[0.0, 0.90, 1.70]) + 1

    # Zero-inflated balance scaled to salary & tenure
    has_balance_prob = np.clip(
        0.64 + 0.10 * (countries == "Germany") + 0.08 * (log_sal_z > 0.5) - 0.06 * (log_sal_z < -0.5),
        0.45,
        0.90,
    )
    has_balance = rng.random(n) < has_balance_prob
    savings_ratio = rng.lognormal(mean=np.log(0.75 + 0.09 * tenure), sigma=0.55, size=n)
    pos_balance = np.clip(estimated_salary * savings_ratio, 500.0, 250_000.0)
    balance = np.where(has_balance, np.round(pos_balance, 2), 0.0)

    cc_prob = _sigmoid(-0.35 + 0.005 * (credit_score - 620) + 0.40 * log_sal_z + 0.35 * (products_number >= 2))
    credit_card = (rng.random(n) < cc_prob).astype(int)

    act_prob = _sigmoid(0.05 + 0.25 * (products_number - 1) - 0.012 * np.maximum(age - 58, 0))
    active_member = (rng.random(n) < act_prob).astype(int)

    fakers = {
        "France": Faker("fr_FR"),
        "Germany": Faker("de_DE"),
        "Spain": Faker("es_ES"),
    }
    for idx, fk in enumerate(fakers.values()):
        fk.seed_instance(SEED + idx)

    full_names: list[str] = []
    emails: list[str] = []
    open_date_objs: list[date] = []
    open_dates_str: list[str] = []

    day_offsets = rng.integers(0, 365, size=n)
    zero_tenure_offsets = rng.integers(15, 360, size=n)

    for i in range(n):
        c = countries[i]
        fk = fakers[c]
        first = fk.first_name_male() if genders[i] == "Male" else fk.first_name_female()
        last = fk.last_name()
        full_names.append(f"{first} {last}")

        domain = EMAIL_DOMAINS[c][rng.integers(0, len(EMAIL_DOMAINS[c]))]
        suffix = customer_ids[i][-3:]
        emails.append(f"{_slugify(first)}.{_slugify(last)}{suffix}@{domain}")

        t = int(tenure[i])
        days_ago = int(zero_tenure_offsets[i]) if t == 0 else t * 365 + int(day_offsets[i])
        od = SNAPSHOT_DATE - timedelta(days=days_ago)
        open_date_objs.append(od)
        open_dates_str.append(od.isoformat())

    channel_probs = np.zeros((n, 3), dtype=float)
    young = age < 35
    mid = (age >= 35) & (age <= 55)
    senior = age > 55

    channel_probs[young] = [0.76, 0.17, 0.07]
    channel_probs[mid] = [0.56, 0.28, 0.16]
    channel_probs[senior] = [0.28, 0.36, 0.36]

    active_mask = active_member == 1
    channel_probs[active_mask, 0] += 0.08
    channel_probs[active_mask, 1] -= 0.04
    channel_probs[active_mask, 2] -= 0.04

    noise = rng.normal(0.0, 0.04, size=(n, 3))
    channel_probs = np.clip(channel_probs + noise, 0.03, 0.95)
    channel_probs = channel_probs / channel_probs.sum(axis=1, keepdims=True)

    channels = np.array(["Mobile App", "ATM", "Branch"])
    u = rng.random(n)
    cum = np.cumsum(channel_probs, axis=1)
    pref_idx = np.clip((u[:, None] > cum).sum(axis=1), 0, 2)
    preferred_channel = channels[pref_idx]

    latent_dissatisfaction = (
        rng.normal(0.0, 1.0, size=n)
        + 0.50 * (active_member == 0)
        - 0.42 * (products_number - 1)
        + 0.18 * (countries == "Germany")
    )

    customers_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "full_name": full_names,
            "email": emails,
            "country": countries,
            "gender": genders,
            "age": age,
            "tenure": tenure,
            "account_open_date": open_dates_str,
            "credit_score": credit_score,
            "estimated_salary": estimated_salary,
            "balance": balance,
            "products_number": products_number,
            "credit_card": credit_card,
            "active_member": active_member,
            "preferred_channel": preferred_channel,
        }
    )
    return customers_df, channel_probs, latent_dissatisfaction, open_date_objs


def _series_ols_slope_and_cv(y: np.ndarray) -> tuple[float, float]:
    n = len(y)
    mean_y = float(y.mean()) if n > 0 else 0.0
    if n < 3 or mean_y <= 1e-6:
        return 0.0, 0.0
    x = np.arange(n, dtype=float)
    x_c = x - x.mean()
    denom = float(np.dot(x_c, x_c))
    slope = float(np.dot(x_c, y - mean_y) / denom) if denom > 1e-9 else 0.0
    return slope / mean_y, float(y.std(ddof=0) / mean_y)


def generate_monthly_behavior(
    customers_df: pd.DataFrame,
    channel_probs: np.ndarray,
    latent_dissatisfaction: np.ndarray,
    open_date_objs: list[date],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate 2025 monthly behavior respecting:
      - Only active months >= account_open_date month (partial opening month prorated).
      - `tx_total_amount` computed strictly from `successful_tx_count = tx_count - failed_tx_count`.
      - OLS full-year slopes computed strictly on FULL calendar months (excluding partial opening month).
    """
    n = len(customers_df)
    m = len(MONTHS)

    customer_ids = customers_df["customer_id"].to_numpy()
    countries = customers_df["country"].to_numpy()
    active = customers_df["active_member"].to_numpy()
    balance = customers_df["balance"].to_numpy()
    salary = customers_df["estimated_salary"].to_numpy()
    products = customers_df["products_number"].to_numpy()
    credit_card = customers_df["credit_card"].to_numpy()

    season_matrix = np.zeros((n, m), dtype=float)
    for c_name, vec in COUNTRY_SEASONALITY.items():
        season_matrix[countries == c_name] = vec

    active_month_mask = np.ones((n, m), dtype=bool)
    full_month_mask = np.ones((n, m), dtype=bool)
    proration = np.ones((n, m), dtype=float)

    for i, od in enumerate(open_date_objs):
        if od.year == 2025:
            start_idx = od.month - 1
            if start_idx > 0:
                active_month_mask[i, :start_idx] = False
                full_month_mask[i, :start_idx] = False
                proration[i, :start_idx] = 0.0
            if od.day > 1:
                full_month_mask[i, start_idx] = False
            days_in_m = MONTH_DAYS[start_idx]
            remaining_days = days_in_m - od.day + 1
            proration[i, start_idx] = max(remaining_days / days_in_m, 0.05)

    engagement_factor = rng.lognormal(mean=0.0, sigma=0.36, size=n)
    base_tx_rate = np.where(active == 1, 13.5, 5.5)
    base_tx_rate += np.where(balance > 0, 2.0, 0.0)
    base_tx_rate += 1.5 * (products - 1)
    base_tx_rate += np.where(credit_card == 1, 1.5, 0.0)
    base_tx_rate = base_tx_rate * engagement_factor

    mobile_affinity = channel_probs[:, 0]
    base_login_rate = np.where(active == 1, 23.0, 8.5) * (0.45 + 0.95 * mobile_affinity)
    base_login_rate = base_login_rate * rng.lognormal(mean=0.0, sigma=0.30, size=n)

    # 5 diverse full-year behavioral trajectories
    t_grid = np.linspace(0.0, 1.0, m)
    h2_ramp = np.clip((t_grid - 0.35) / 0.65, 0.0, 1.0)
    mid_year_dip_curve = np.exp(-((t_grid - 0.50) / 0.18) ** 2)
    trend_matrix = np.ones((n, m), dtype=float)

    decline_prob = _sigmoid(-1.30 + 0.90 * latent_dissatisfaction)
    u_traj = rng.random(n)
    gradual_decline = u_traj < (decline_prob * 0.50)
    sharp_h2_decline = (u_traj >= (decline_prob * 0.50)) & (u_traj < decline_prob)
    rem_mask = u_traj >= decline_prob
    u_rem = rng.random(n)
    mid_dip_recover = rem_mask & (u_rem < 0.16)
    steady_growth = rem_mask & (u_rem >= 0.16) & (u_rem < 0.34)

    if gradual_decline.any():
        drop = rng.uniform(0.30, 0.65, size=int(gradual_decline.sum()))[:, None]
        trend_matrix[gradual_decline] = 1.0 - drop * t_grid[None, :]
    if sharp_h2_decline.any():
        drop = rng.uniform(0.45, 0.80, size=int(sharp_h2_decline.sum()))[:, None]
        trend_matrix[sharp_h2_decline] = 1.0 - drop * (h2_ramp[None, :] ** 1.3)
    if mid_dip_recover.any():
        dip_depth = rng.uniform(0.25, 0.50, size=int(mid_dip_recover.sum()))[:, None]
        trend_matrix[mid_dip_recover] = 1.0 - dip_depth * mid_year_dip_curve[None, :]
    if steady_growth.any():
        lift = rng.uniform(0.15, 0.45, size=int(steady_growth.sum()))[:, None]
        trend_matrix[steady_growth] = 1.0 + lift * t_grid[None, :]

    lambda_tx = np.clip(base_tx_rate[:, None] * season_matrix * trend_matrix * proration, 0.0, 120.0)
    tx_count = np.where(active_month_mask, rng.poisson(lambda_tx), 0)

    # Generate failed_tx_count FIRST so tx_total_amount excludes failed transactions!
    fail_prob = np.clip(0.010 + 0.010 * (latent_dissatisfaction > 0.7), 0.004, 0.05)
    failed_tx_count = rng.binomial(tx_count, fail_prob[:, None])
    successful_tx_count = tx_count - failed_tx_count

    # tx_total_amount strictly reflects SETTLED / SUCCESSFUL transactions only
    base_ticket = 28.0 + 0.0014 * salary + 0.00035 * balance
    monthly_ticket = base_ticket[:, None] * rng.lognormal(mean=0.0, sigma=0.28, size=(n, m))
    tx_total_amount = np.where(successful_tx_count > 0, np.round(successful_tx_count * monthly_ticket, 2), 0.0)

    lambda_login = np.clip(base_login_rate[:, None] * season_matrix * trend_matrix * proration, 0.0, 150.0)
    app_login_count = np.where(active_month_mask, rng.poisson(lambda_login), 0)

    p_mob = np.repeat(channel_probs[:, 0:1], m, axis=1)
    p_atm = np.repeat(channel_probs[:, 1:2], m, axis=1)
    p_rem = np.clip(1.0 - p_mob, 1e-6, 1.0)
    p_atm_given_not_mob = np.clip(p_atm / p_rem, 0.0, 1.0)

    mobile_tx_count = rng.binomial(tx_count, p_mob)
    rem_tx = tx_count - mobile_tx_count
    atm_tx_count = rng.binomial(rem_tx, p_atm_given_not_mob)
    branch_tx_count = rem_tx - atm_tx_count

    last_tx_dates: list[str] = []
    tx_trend_slope = np.zeros(n, dtype=float)
    login_trend_slope = np.zeros(n, dtype=float)
    tx_volatility_cv = np.zeros(n, dtype=float)

    for i in range(n):
        od = open_date_objs[i]
        # Compute OLS slope strictly on FULL months (excludes partial opening month)
        full_idx = np.flatnonzero(full_month_mask[i])
        tx_slope, tx_cv = _series_ols_slope_and_cv(tx_count[i, full_idx].astype(float))
        lg_slope, _ = _series_ols_slope_and_cv(app_login_count[i, full_idx].astype(float))
        tx_trend_slope[i] = tx_slope
        login_trend_slope[i] = lg_slope
        tx_volatility_cv[i] = tx_cv

        # last_tx_date from latest month with at least 1 successful (or attempted) tx
        active_tx_months = np.flatnonzero((tx_count[i] > 0) & active_month_mask[i])
        if len(active_tx_months) > 0:
            last_m_idx = int(active_tx_months[-1])
            max_day = MONTH_DAYS[last_m_idx]
            min_day = od.day if (od.year == 2025 and od.month == last_m_idx + 1) else 1
            cnt = int(tx_count[i, last_m_idx])
            day_frac = rng.beta(a=max(1.0, min(cnt, 10) * 0.8), b=1.2)
            tx_day = int(np.clip(np.round(min_day + day_frac * (max_day - min_day)), min_day, max_day))
            last_tx_dates.append(f"2025-{last_m_idx + 1:02d}-{tx_day:02d}")
        else:
            if od.year == 2025:
                last_tx_dates.append(od.isoformat())
            else:
                days_before = int(rng.integers(1, 90))
                last_tx_dates.append((date(2024, 12, 31) - timedelta(days=days_before)).isoformat())

    flat_mask = active_month_mask.ravel()
    monthly_df = pd.DataFrame(
        {
            "customer_id": np.repeat(customer_ids, m)[flat_mask],
            "year_month": np.tile(MONTHS, n)[flat_mask],
            "tx_count": tx_count.ravel()[flat_mask],
            "tx_total_amount": tx_total_amount.ravel()[flat_mask],
            "app_login_count": app_login_count.ravel()[flat_mask],
            "mobile_tx_count": mobile_tx_count.ravel()[flat_mask],
            "atm_tx_count": atm_tx_count.ravel()[flat_mask],
            "branch_tx_count": branch_tx_count.ravel()[flat_mask],
            "failed_tx_count": failed_tx_count.ravel()[flat_mask],
        }
    )

    return (
        monthly_df,
        last_tx_dates,
        failed_tx_count,
        active_month_mask,
        proration,
        tx_trend_slope,
        login_trend_slope,
        tx_volatility_cv,
    )


def generate_complaints_causal_monthly(
    customers_df: pd.DataFrame,
    failed_tx_matrix: np.ndarray,
    active_month_mask: np.ndarray,
    proration: np.ndarray,
    latent_dissatisfaction: np.ndarray,
    open_date_objs: list[date],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Generate customer service complaints MONTH-BY-MONTH with strict temporal causality
    and zero post-snapshot (2025-12-31) leakage:
      1. In month `m`, expected tickets depend ONLY on dissatisfaction + failed_tx in month `m`
         and lagged month `m-1` (never future failed transactions!).
      2. `complaint_date` is sampled strictly inside month `m` and `>= account_open_date`.
      3. Snapshot cutoff (`2025-12-31`): if `complaint_date + simulated_res_days > 2025-12-31`,
         the ticket is still OPEN as of snapshot -> `is_resolved = 0`,
         `resolution_days = (2025-12-31 - complaint_date).days` (elapsed open days >= 0),
         and `satisfaction_score = NaN` (no post-resolution CSAT exists yet).
    """
    n, m = failed_tx_matrix.shape
    customer_ids = customers_df["customer_id"].to_numpy()

    # Lagged failed tx (month m-1, zero for Jan)
    prev_failed = np.zeros_like(failed_tx_matrix)
    prev_failed[:, 1:] = failed_tx_matrix[:, :-1]

    # Monthly ticket arrival rate lambda_{i, m}
    base_monthly_lam = (0.020 + 0.036 * np.maximum(latent_dissatisfaction, 0.0))[:, None] * proration
    failed_trigger = 0.09 * failed_tx_matrix + 0.04 * prev_failed
    lam_matrix = np.where(active_month_mask, base_monthly_lam + failed_trigger, 0.0)

    ticket_counts = rng.poisson(lam_matrix)
    total_tickets = int(ticket_counts.sum())

    # Expand (customer_idx, month_idx) per ticket
    cust_idx_grid = np.repeat(np.arange(n)[:, None], m, axis=1)
    month_idx_grid = np.repeat(np.arange(m)[None, :], n, axis=0)

    t_cust_idx = np.repeat(cust_idx_grid.ravel(), ticket_counts.ravel())
    t_month_idx = np.repeat(month_idx_grid.ravel(), ticket_counts.ravel())
    t_dissat = latent_dissatisfaction[t_cust_idx]

    complaint_dates_obj: list[date] = []
    complaint_dates_str: list[str] = []
    days_to_snapshot = np.zeros(total_tickets, dtype=int)

    for k in range(total_tickets):
        ci = int(t_cust_idx[k])
        mi = int(t_month_idx[k])
        od = open_date_objs[ci]
        max_day = MONTH_DAYS[mi]
        min_day = od.day if (od.year == 2025 and od.month == mi + 1) else 1
        c_day = int(rng.integers(min_day, max_day + 1))
        c_dt = date(2025, mi + 1, c_day)
        complaint_dates_obj.append(c_dt)
        complaint_dates_str.append(c_dt.isoformat())
        days_to_snapshot[k] = (SNAPSHOT_DATE - c_dt).days

    cat_probs = [0.22, 0.24, 0.18, 0.16, 0.12, 0.08]
    categories = rng.choice(COMPLAINT_CATEGORIES, size=total_tickets, p=cat_probs)
    sup_probs = [0.45, 0.28, 0.19, 0.08]
    support_channels = rng.choice(SUPPORT_CHANNELS, size=total_tickets, p=sup_probs)

    # Underlying resolution propensity & duration
    resolve_prob = _sigmoid(1.9 - 0.55 * np.maximum(t_dissat, 0.0))
    sim_resolved = (rng.random(total_tickets) < resolve_prob).astype(int)

    res_scale = 2.3 + 1.5 * np.maximum(t_dissat, 0.0) + 4.5 * (1 - sim_resolved)
    sim_res_days = np.clip(np.round(rng.gamma(shape=1.6, scale=res_scale)).astype(int), 1, 35)

    # STRICT SNAPSHOT CUTOFF (2025-12-31): no future resolution or post-2025 CSAT leakage!
    exceeds_snapshot = sim_res_days > days_to_snapshot
    is_resolved = np.where(exceeds_snapshot, 0, sim_resolved).astype(int)
    resolution_days = np.where(exceeds_snapshot, days_to_snapshot, sim_res_days).astype(float)

    # CSAT (1-5) exists ONLY for tickets resolved on or before 2025-12-31; NaN for open tickets
    sat_mean = 4.2 - 1.5 * (1 - is_resolved) - 0.06 * resolution_days - 0.25 * np.maximum(t_dissat, 0.0)
    sat_vals = np.clip(np.round(sat_mean + rng.normal(0.0, 0.75, size=total_tickets)), 1, 5).astype(float)
    satisfaction_score = np.where(is_resolved == 1, sat_vals, np.nan)

    ticket_ids = [f"TKT-2025-{i + 1:06d}" for i in range(total_tickets)]

    complaints_df = pd.DataFrame(
        {
            "ticket_id": ticket_ids,
            "customer_id": customer_ids[t_cust_idx],
            "complaint_date": complaint_dates_str,
            "complaint_category": categories,
            "support_channel": support_channels,
            "resolution_days": resolution_days,
            "is_resolved": is_resolved,
            "satisfaction_score": satisfaction_score,
        }
    )

    total_per_cust = np.bincount(t_cust_idx, minlength=n)
    unresolved_per_cust = np.bincount(t_cust_idx, weights=(1 - is_resolved), minlength=n)
    return complaints_df, total_per_cust, unresolved_per_cust


def generate_churn_labels(
    customers_df: pd.DataFrame,
    tx_trend_slope: np.ndarray,
    login_trend_slope: np.ndarray,
    tx_volatility_cv: np.ndarray,
    total_complaints: np.ndarray,
    unresolved_complaints: np.ndarray,
    total_failed_tx: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    age = customers_df["age"].to_numpy()
    tenure = customers_df["tenure"].to_numpy()
    active = customers_df["active_member"].to_numpy()
    products = customers_df["products_number"].to_numpy()
    country = customers_df["country"].to_numpy()
    credit_score = customers_df["credit_score"].to_numpy()

    logit = (
        -1.10
        - 0.62 * (products - 1)
        - 0.08 * tenure
        - 0.85 * active
        + 0.032 * (age - 39.0)
        - 0.0010 * np.maximum(age - 62.0, 0.0) ** 2
        + 0.25 * (country == "Germany")
        - 0.0015 * (credit_score - 630.0)
        - 8.5 * np.clip(tx_trend_slope, -0.20, 0.15)
        - 4.5 * np.clip(login_trend_slope, -0.20, 0.15)
        + 0.60 * np.clip(tx_volatility_cv - 0.30, 0.0, 1.0)
        + 0.35 * np.minimum(total_complaints, 4)
        + 0.70 * np.minimum(unresolved_complaints, 3)
        + 0.07 * np.minimum(total_failed_tx, 6)
        + rng.normal(0.0, 0.55, size=len(customers_df))
    )
    return (rng.random(len(customers_df)) < _sigmoid(logit)).astype(int)


def inject_raw_defects(
    customers_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    complaints_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # --- 1. Customers Raw Defects ---
    cust = customers_df.copy()
    cust["credit_score"] = cust["credit_score"].astype(float)
    n_p = len(cust)

    bad_age_idx = rng.choice(n_p, size=int(0.004 * n_p), replace=False)
    half_a = len(bad_age_idx) // 2
    cust.loc[bad_age_idx[:half_a], "age"] = rng.choice([-5, 0, 8, 12, 15], size=half_a)
    cust.loc[bad_age_idx[half_a:], "age"] = rng.integers(115, 155, size=len(bad_age_idx) - half_a)

    pos_bal_idx = cust.index[cust["balance"] > 0].to_numpy()
    neg_bal_idx = rng.choice(pos_bal_idx, size=int(0.005 * n_p), replace=False)
    cust.loc[neg_bal_idx, "balance"] = -cust.loc[neg_bal_idx, "balance"]

    miss_email_idx = rng.choice(n_p, size=int(0.015 * n_p), replace=False)
    cust.loc[miss_email_idx, "email"] = np.nan

    miss_cs_idx = rng.choice(n_p, size=int(0.010 * n_p), replace=False)
    cust.loc[miss_cs_idx, "credit_score"] = np.nan

    dirty_ch_idx = rng.choice(n_p, size=int(0.020 * n_p), replace=False)
    dirty_ch_map = {
        "Mobile App": ["mobile_app", "MOBILE APP", "Mobile app ", "app"],
        "ATM": ["atm", "A.T.M.", " ATM"],
        "Branch": ["branch", "BRANCH", "Branch "],
    }
    for idx in dirty_ch_idx:
        val = cust.at[idx, "preferred_channel"]
        variants = dirty_ch_map[val]
        cust.at[idx, "preferred_channel"] = variants[rng.integers(0, len(variants))]

    dirty_ctry_idx = rng.choice(n_p, size=int(0.010 * n_p), replace=False)
    dirty_ctry_map = {
        "France": ["france", "FRANCE", "France ", "FR"],
        "Germany": ["germany", "GERMANY", "DE"],
        "Spain": ["spain", "SPAIN", "ES "],
    }
    for idx in dirty_ctry_idx:
        val = cust.at[idx, "country"]
        variants = dirty_ctry_map[val]
        cust.at[idx, "country"] = variants[rng.integers(0, len(variants))]

    dup_p_idx = rng.choice(n_p, size=int(0.005 * n_p), replace=False)
    cust = pd.concat([cust, cust.iloc[dup_p_idx]], ignore_index=True)

    # --- 2. Monthly Behavior Raw Defects ---
    mon = monthly_df.copy()
    mon["app_login_count"] = mon["app_login_count"].astype(float)
    n_m = len(mon)

    miss_login_idx = rng.choice(n_m, size=int(0.012 * n_m), replace=False)
    mon.loc[miss_login_idx, "app_login_count"] = np.nan

    miss_amt_idx = rng.choice(n_m, size=int(0.008 * n_m), replace=False)
    mon.loc[miss_amt_idx, "tx_total_amount"] = np.nan

    non_null_pos = mon.index[(mon["tx_total_amount"].notna()) & (mon["tx_total_amount"] > 0)].to_numpy()
    neg_amt_idx = rng.choice(non_null_pos, size=int(0.003 * n_m), replace=False)
    mon.loc[neg_amt_idx, "tx_total_amount"] = -mon.loc[neg_amt_idx, "tx_total_amount"]

    non_null_login = mon.index[mon["app_login_count"].notna()].to_numpy()
    out_login_idx = rng.choice(non_null_login, size=int(0.002 * n_m), replace=False)
    mon.loc[out_login_idx, "app_login_count"] = rng.integers(250, 601, size=len(out_login_idx)).astype(float)

    dup_m_idx = rng.choice(n_m, size=int(0.004 * n_m), replace=False)
    mon = pd.concat([mon, mon.iloc[dup_m_idx]], ignore_index=True)

    # --- 3. Complaints Raw Defects ---
    comp = complaints_df.copy()
    n_c = len(comp)

    # Inject 3% survey non-response ONLY among resolved tickets (unresolved already have NaN CSAT)
    resolved_idx = comp.index[comp["is_resolved"] == 1].to_numpy()
    miss_sat_idx = rng.choice(resolved_idx, size=int(0.030 * len(resolved_idx)), replace=False)
    comp.loc[miss_sat_idx, "satisfaction_score"] = np.nan

    miss_res_idx = rng.choice(n_c, size=int(0.015 * n_c), replace=False)
    comp.loc[miss_res_idx, "resolution_days"] = np.nan

    dirty_cat_idx = rng.choice(n_c, size=int(0.020 * n_c), replace=False)
    for idx in dirty_cat_idx:
        val = comp.at[idx, "complaint_category"]
        style = rng.integers(0, 3)
        if style == 0:
            comp.at[idx, "complaint_category"] = val.lower()
        elif style == 1:
            comp.at[idx, "complaint_category"] = val.upper()
        else:
            comp.at[idx, "complaint_category"] = val.replace(" ", "_")

    non_null_res = comp.index[comp["resolution_days"].notna()].to_numpy()
    bad_res_idx = rng.choice(non_null_res, size=max(1, int(0.005 * n_c)), replace=False)
    half_r = len(bad_res_idx) // 2
    comp.loc[bad_res_idx[:half_r], "resolution_days"] = -rng.integers(1, 6, size=half_r).astype(float)
    comp.loc[bad_res_idx[half_r:], "resolution_days"] = rng.integers(120, 240, size=len(bad_res_idx) - half_r).astype(float)

    dup_c_idx = rng.choice(n_c, size=int(0.008 * n_c), replace=False)
    comp = pd.concat([comp, comp.iloc[dup_c_idx]], ignore_index=True)

    return cust, mon, comp


def main() -> None:
    RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print(f"[1/5] Generating {N_CUSTOMERS:,} domain-calibrated EU customer profiles ...")
    customers_df, channel_probs, latent_dissat, open_date_objs = generate_customers_base(N_CUSTOMERS, rng)

    print("[2/5] Generating country-seasonal monthly behavior (successful-only spend + full-month OLS) ...")
    (
        monthly_df,
        last_tx_dates,
        failed_tx_matrix,
        active_month_mask,
        proration,
        tx_trend_slope,
        login_trend_slope,
        tx_volatility_cv,
    ) = generate_monthly_behavior(customers_df, channel_probs, latent_dissat, open_date_objs, rng)
    customers_df["last_tx_date"] = last_tx_dates

    print("[3/5] Generating causal monthly complaints (strict <= 2025-12-31 snapshot cutoff) ...")
    complaints_df, total_complaints, unresolved_complaints = generate_complaints_causal_monthly(
        customers_df, failed_tx_matrix, active_month_mask, proration, latent_dissat, open_date_objs, rng
    )
    print(f"      Generated {len(complaints_df):,} clean causal complaint tickets.")

    print("[4/5] Sampling forward causal Q1-2026 churn labels ...")
    total_failed_tx = failed_tx_matrix.sum(axis=1)
    customers_df["churn"] = generate_churn_labels(
        customers_df,
        tx_trend_slope,
        login_trend_slope,
        tx_volatility_cv,
        total_complaints,
        unresolved_complaints,
        total_failed_tx,
        rng,
    )
    print(f"      Generated churn rate: {customers_df['churn'].mean() * 100:.2f}% ({customers_df['churn'].sum():,} churned).")

    # Verify causal, temporal, and financial invariants before defect injection
    open_ym = dict(zip(customers_df["customer_id"], customers_df["account_open_date"].str[:7]))
    open_dt = dict(zip(customers_df["customer_id"], customers_df["account_open_date"]))
    assert (monthly_df["year_month"] >= monthly_df["customer_id"].map(open_ym)).all()
    assert (customers_df["last_tx_date"] >= customers_df["account_open_date"]).all()
    assert (complaints_df["complaint_date"] >= complaints_df["customer_id"].map(open_dt)).all()

    # Assert zero post-snapshot resolution leakage
    res_only = complaints_df[complaints_df["is_resolved"] == 1]
    res_end = pd.to_datetime(res_only["complaint_date"]) + pd.to_timedelta(res_only["resolution_days"], unit="D")
    assert (res_end <= pd.Timestamp(SNAPSHOT_DATE)).all(), "Post-snapshot resolution leakage detected!"
    # Assert successful-only spend
    zero_succ = (monthly_df["tx_count"] - monthly_df["failed_tx_count"]) == 0
    assert (monthly_df.loc[zero_succ, "tx_total_amount"] == 0.0).all(), "Failed tx included in spend!"
    print("      All causal, temporal, snapshot-cutoff, and successful-spend assertions: PASS.")

    print("[5/5] Injecting controlled raw ingestion defects (1-3%) & saving CSVs ...")
    cust_raw, mon_raw, comp_raw = inject_raw_defects(customers_df, monthly_df, complaints_df, rng)

    for name, df in [
        ("customers_raw.csv", cust_raw),
        ("monthly_behavior_raw.csv", mon_raw),
        ("customer_complaints_raw.csv", comp_raw),
    ]:
        out_path = RAW_OUTPUT_DIR / name
        df.to_csv(out_path, index=False)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"  - {name:30s} | {len(df):>7,} rows x {df.shape[1]:>2} cols | {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
