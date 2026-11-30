"""
Module 1 — 100% Standalone Synthetic Digital Bank Data Generator
Digital Bank Customer Churn Prediction & Segmentation Project

Generates a complete, self-contained synthetic banking dataset from scratch
(zero dependency on external CSV files), consisting of three normalized raw tables:
  1. data/raw/customers_raw.csv            (10,000 customers + ~0.5% raw duplicates)
  2. data/raw/monthly_behavior_raw.csv     (10,000 customers x 12 months + ~0.4% raw duplicates)
  3. data/raw/customer_complaints_raw.csv  (~4,500-5,500 support tickets + ~0.8% raw duplicates)

Causal Generation Flow (Forward Generative Model — No Data Leakage):
  Step 1: Demographics & Account Profile (country, gender, age, tenure, credit_score,
          estimated_salary, balance, products_number, credit_card, active_member,
          preferred_channel, localized Faker name/email).
  Step 2: 12-Month Behavioral & Transactional History (2025-01 to 2025-12) driven by
          latent customer archetypes (Stable, Growing, Mild Decline, Sharp Decline)
          + European retail banking seasonality + channel split + failed transactions.
  Step 3: Customer Service Complaints driven by failed transactions, multi-product
          complexity, and latent dissatisfaction.
  Step 4: Churn Label (`churn` in {0, 1}) sampled from a calibrated logistic probability
          model combining demographics, account profile, H2 behavioral decline, and
          unresolved complaints (target churn rate ~20-21%, realistic stochastic overlap).
  Step 5: Inject controlled raw ingestion defects (1-3%), including invalid ages,
          negative balances, missing values, inconsistent categories, outliers, and
          duplicates for Module 3 (Data Cleaning) before/after documentation.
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

# European retail banking monthly seasonality (Jan/Feb dip -> Summer -> Nov/Dec peak)
SEASONALITY = np.array(
    [0.90, 0.88, 0.98, 1.00, 1.02, 1.05, 1.08, 1.06, 1.00, 1.02, 1.10, 1.18],
    dtype=float,
)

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
    """Normalize accented European characters into clean ASCII email tokens."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", ".", ascii_only.lower()).strip(".")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_customers_base(
    n: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Generate standalone customer demographics, account profile, localized identity,
    and channel affinities from scratch.

    Returns:
      - customers_df (clean before defect injection, without last_tx_date & churn yet)
      - channel_probs: (N, 3) array of [Mobile App, ATM, Branch] probabilities
      - latent_dissatisfaction: (N,) continuous latent factor driving friction/decline
    """
    customer_ids = np.array([f"CUST-{100001 + i:06d}" for i in range(n)])
    countries = rng.choice(COUNTRIES, size=n, p=COUNTRY_PROBS)
    genders = rng.choice(["Male", "Female"], size=n, p=[0.52, 0.48])

    # Age: realistic retail banking distribution (18-85, mean ~39)
    age = np.clip(np.round(rng.normal(39.0, 11.5, size=n)), 18, 85).astype(int)

    # Tenure: 0-10 years, logically bounded by (age - 18)
    raw_tenure = rng.integers(0, 11, size=n)
    tenure = np.minimum(raw_tenure, age - 18)

    # Estimated annual salary (EUR): correlated with age curve & country
    age_income_boost = 1.0 + 0.25 * np.exp(-((age - 46.0) / 14.0) ** 2)
    country_mult = np.where(countries == "Germany", 1.12, np.where(countries == "France", 1.00, 0.88))
    base_salary = rng.lognormal(mean=np.log(72_000), sigma=0.45, size=n)
    estimated_salary = np.round(np.clip(base_salary * age_income_boost * country_mult, 18_000.0, 220_000.0), 2)

    # Credit score (350-850): mildly correlated with age, tenure, and salary
    cs_mean = (
        615.0
        + 0.75 * (age - 39.0)
        + 3.5 * tenure
        + 0.00025 * (estimated_salary - 80_000.0)
    )
    credit_score = np.clip(np.round(cs_mean + rng.normal(0.0, 88.0, size=n)), 350, 850).astype(int)

    # Account balance (EUR): ~30% zero-balance transactional accounts; ~70% positive balance
    has_balance_prob = np.where(countries == "Germany", 0.92, 0.62)
    has_balance = rng.random(n) < has_balance_prob
    bal_mean = 70_000.0 + 0.35 * estimated_salary + 1_200.0 * tenure
    pos_balance = np.clip(bal_mean + rng.normal(0.0, 35_000.0, size=n), 2_500.0, 260_000.0)
    balance = np.where(has_balance, np.round(pos_balance, 2), 0.0)

    # Number of bank products (1-4)
    products_number = rng.choice([1, 2, 3, 4], size=n, p=[0.48, 0.42, 0.08, 0.02])

    # Credit card ownership (correlated with credit_score & salary)
    cc_prob = _sigmoid(-0.2 + 0.004 * (credit_score - 600) + 0.000005 * (estimated_salary - 75_000))
    credit_card = (rng.random(n) < cc_prob).astype(int)

    # Active member flag (~54% active)
    act_prob = _sigmoid(0.15 - 0.01 * np.maximum(age - 55, 0) + 0.25 * (products_number == 2))
    active_member = (rng.random(n) < act_prob).astype(int)

    # Localized Faker names, emails, and account_open_date
    fakers = {
        "France": Faker("fr_FR"),
        "Germany": Faker("de_DE"),
        "Spain": Faker("es_ES"),
    }
    for idx, fk in enumerate(fakers.values()):
        fk.seed_instance(SEED + idx)

    full_names: list[str] = []
    emails: list[str] = []
    open_dates: list[str] = []
    day_offsets = rng.integers(0, 365, size=n)
    zero_tenure_offsets = rng.integers(30, 360, size=n)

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
        open_dates.append((SNAPSHOT_DATE - timedelta(days=days_ago)).isoformat())

    # Channel affinity probabilities: [Mobile App, ATM, Branch]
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

    # Latent dissatisfaction factor (higher for inactive, 3-4 product friction, etc.)
    latent_dissatisfaction = (
        rng.normal(0.0, 1.0, size=n)
        + 0.45 * (active_member == 0)
        + 0.70 * (products_number >= 3)
        + 0.25 * (countries == "Germany")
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
            "account_open_date": open_dates,
            "credit_score": credit_score,
            "estimated_salary": estimated_salary,
            "balance": balance,
            "products_number": products_number,
            "credit_card": credit_card,
            "active_member": active_member,
            "preferred_channel": preferred_channel,
        }
    )
    return customers_df, channel_probs, latent_dissatisfaction


def generate_monthly_behavior(
    customers_df: pd.DataFrame,
    channel_probs: np.ndarray,
    latent_dissatisfaction: np.ndarray,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    """
    Generate 12 months (2025-01 to 2025-12) of transactional & app engagement data.

    Returns:
      - monthly_df (120,000 clean rows)
      - last_tx_dates (length N)
      - total_failed_tx (length N)
      - q4_vs_q3_tx_ratio (length N, used in forward churn model)
    """
    n = len(customers_df)
    m = len(MONTHS)

    customer_ids = customers_df["customer_id"].to_numpy()
    active = customers_df["active_member"].to_numpy()
    balance = customers_df["balance"].to_numpy()
    salary = customers_df["estimated_salary"].to_numpy()
    products = customers_df["products_number"].to_numpy()
    credit_card = customers_df["credit_card"].to_numpy()

    # Latent customer engagement heterogeneity (creates natural RFM clusters)
    engagement_factor = rng.lognormal(mean=0.0, sigma=0.36, size=n)

    base_tx_rate = np.where(active == 1, 14.0, 6.0)
    base_tx_rate += np.where(balance > 0, 2.5, 0.0)
    base_tx_rate += np.where(products >= 2, 2.0, 0.0)
    base_tx_rate += np.where(credit_card == 1, 1.5, 0.0)
    base_tx_rate = base_tx_rate * engagement_factor

    mobile_affinity = channel_probs[:, 0]
    base_login_rate = np.where(active == 1, 24.0, 9.0) * (0.45 + 0.95 * mobile_affinity)
    base_login_rate = base_login_rate * rng.lognormal(mean=0.0, sigma=0.30, size=n)

    # Trajectory archetypes driven probabilistically by latent_dissatisfaction
    t_grid = np.linspace(0.0, 1.0, m)
    h2_ramp = np.clip((t_grid - 0.35) / 0.65, 0.0, 1.0)
    trend_matrix = np.ones((n, m), dtype=float)

    decline_prob = _sigmoid(-1.35 + 0.85 * latent_dissatisfaction)
    u_traj = rng.random(n)
    strong_decline = u_traj < (decline_prob * 0.65)
    mild_decline = (u_traj >= (decline_prob * 0.65)) & (u_traj < decline_prob)
    growing = (u_traj >= decline_prob) & (rng.random(n) < 0.14)

    if strong_decline.any():
        drop = rng.uniform(0.45, 0.78, size=strong_decline.sum())[:, None]
        trend_matrix[strong_decline] = 1.0 - drop * (h2_ramp[None, :] ** 1.3)

    if mild_decline.any():
        drop = rng.uniform(0.18, 0.42, size=mild_decline.sum())[:, None]
        trend_matrix[mild_decline] = 1.0 - drop * h2_ramp[None, :]

    if growing.any():
        lift = rng.uniform(0.15, 0.45, size=growing.sum())[:, None]
        trend_matrix[growing] = 1.0 + lift * t_grid[None, :]

    # Monthly transaction count
    lambda_tx = np.clip(base_tx_rate[:, None] * SEASONALITY[None, :] * trend_matrix, 0.05, 120.0)
    tx_count = rng.poisson(lambda_tx)

    # Monthly spend (EUR) scaled by salary & balance
    base_ticket = 45.0 + 0.00075 * salary + 0.00045 * balance
    monthly_ticket = base_ticket[:, None] * rng.lognormal(mean=0.0, sigma=0.28, size=(n, m))
    tx_total_amount = np.where(tx_count > 0, np.round(tx_count * monthly_ticket, 2), 0.0)

    # Monthly app logins
    lambda_login = np.clip(base_login_rate[:, None] * SEASONALITY[None, :] * trend_matrix, 0.05, 150.0)
    app_login_count = rng.poisson(lambda_login)

    # Channel split via sequential binomials (exact multinomial equivalent)
    p_mob = np.repeat(channel_probs[:, 0:1], m, axis=1)
    p_atm = np.repeat(channel_probs[:, 1:2], m, axis=1)
    p_rem = np.clip(1.0 - p_mob, 1e-6, 1.0)
    p_atm_given_not_mob = np.clip(p_atm / p_rem, 0.0, 1.0)

    mobile_tx_count = rng.binomial(tx_count, p_mob)
    rem_tx = tx_count - mobile_tx_count
    atm_tx_count = rng.binomial(rem_tx, p_atm_given_not_mob)
    branch_tx_count = rem_tx - atm_tx_count

    # Failed transactions
    fail_prob = np.clip(
        0.011 + 0.008 * (latent_dissatisfaction > 0.8) + 0.010 * (products >= 3),
        0.005,
        0.06,
    )
    failed_tx_count = rng.binomial(tx_count, fail_prob[:, None])

    # Consistent last_tx_date per customer
    last_tx_dates: list[str] = []
    for i in range(n):
        active_months = np.flatnonzero(tx_count[i] > 0)
        if len(active_months) > 0:
            last_m_idx = int(active_months[-1])
            max_day = MONTH_DAYS[last_m_idx]
            cnt = int(tx_count[i, last_m_idx])
            day_frac = rng.beta(a=max(1.0, min(cnt, 10) * 0.8), b=1.2)
            tx_day = int(np.clip(np.ceil(day_frac * max_day), 1, max_day))
            last_tx_dates.append(f"2025-{last_m_idx + 1:02d}-{tx_day:02d}")
        else:
            days_before = int(rng.integers(1, 90))
            last_tx_dates.append((date(2024, 12, 31) - timedelta(days=days_before)).isoformat())

    # Q4 vs Q3 transaction ratio (for forward churn generation)
    q3_tx = tx_count[:, 6:9].sum(axis=1)
    q4_tx = tx_count[:, 9:12].sum(axis=1)
    q4_vs_q3_tx_ratio = (q4_tx + 1.0) / (q3_tx + 1.0)

    monthly_df = pd.DataFrame(
        {
            "customer_id": np.repeat(customer_ids, m),
            "year_month": np.tile(MONTHS, n),
            "tx_count": tx_count.ravel(),
            "tx_total_amount": tx_total_amount.ravel(),
            "app_login_count": app_login_count.ravel(),
            "mobile_tx_count": mobile_tx_count.ravel(),
            "atm_tx_count": atm_tx_count.ravel(),
            "branch_tx_count": branch_tx_count.ravel(),
            "failed_tx_count": failed_tx_count.ravel(),
        }
    )

    total_failed_tx = failed_tx_count.sum(axis=1)
    return monthly_df, last_tx_dates, total_failed_tx, q4_vs_q3_tx_ratio


def generate_complaints(
    customers_df: pd.DataFrame,
    total_failed_tx: np.ndarray,
    latent_dissatisfaction: np.ndarray,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Generate customer service complaint tickets over 2025.

    Returns:
      - complaints_df (clean before defect injection)
      - total_complaints_per_cust (length N)
      - unresolved_complaints_per_cust (length N)
    """
    n = len(customers_df)
    customer_ids = customers_df["customer_id"].to_numpy()
    products = customers_df["products_number"].to_numpy()

    lam = (
        0.22
        + 0.42 * np.maximum(latent_dissatisfaction, 0.0)
        + 0.30 * (products >= 3)
        + np.minimum(total_failed_tx * 0.05, 0.35)
    )
    n_complaints = rng.poisson(lam)
    total_tickets = int(n_complaints.sum())

    ticket_cust_idx = np.repeat(np.arange(n), n_complaints)
    ticket_customer_ids = customer_ids[ticket_cust_idx]
    ticket_dissat = latent_dissatisfaction[ticket_cust_idx]

    # Dissatisfied customers tend to complain slightly more in H2
    day_of_year = np.where(
        ticket_dissat > 0.7,
        np.clip((rng.beta(1.5, 1.0, size=total_tickets) * 364).astype(int), 0, 364),
        rng.integers(0, 365, size=total_tickets),
    )
    start_2025 = date(2025, 1, 1)
    complaint_dates = [(start_2025 + timedelta(days=int(d))).isoformat() for d in day_of_year]

    cat_probs = [0.22, 0.24, 0.18, 0.16, 0.12, 0.08]
    categories = rng.choice(COMPLAINT_CATEGORIES, size=total_tickets, p=cat_probs)

    sup_probs = [0.45, 0.28, 0.19, 0.08]
    support_channels = rng.choice(SUPPORT_CHANNELS, size=total_tickets, p=sup_probs)

    # Resolution status & speed
    resolve_prob = _sigmoid(1.9 - 0.55 * np.maximum(ticket_dissat, 0.0))
    is_resolved = (rng.random(total_tickets) < resolve_prob).astype(int)

    res_scale = 2.3 + 1.5 * np.maximum(ticket_dissat, 0.0) + 4.5 * (1 - is_resolved)
    resolution_days = np.clip(np.round(rng.gamma(shape=1.6, scale=res_scale)).astype(int), 1, 35)

    # CSAT (1-5)
    sat_mean = 4.2 - 1.5 * (1 - is_resolved) - 0.06 * resolution_days - 0.25 * np.maximum(ticket_dissat, 0.0)
    satisfaction_score = np.clip(np.round(sat_mean + rng.normal(0.0, 0.75, size=total_tickets)), 1, 5).astype(int)

    ticket_ids = [f"TKT-2025-{i + 1:06d}" for i in range(total_tickets)]

    complaints_df = pd.DataFrame(
        {
            "ticket_id": ticket_ids,
            "customer_id": ticket_customer_ids,
            "complaint_date": complaint_dates,
            "complaint_category": categories,
            "support_channel": support_channels,
            "resolution_days": resolution_days,
            "is_resolved": is_resolved,
            "satisfaction_score": satisfaction_score,
        }
    )

    unresolved_per_cust = np.bincount(ticket_cust_idx, weights=(1 - is_resolved), minlength=n)
    return complaints_df, n_complaints, unresolved_per_cust


def generate_churn_labels(
    customers_df: pd.DataFrame,
    q4_vs_q3_tx_ratio: np.ndarray,
    total_complaints: np.ndarray,
    unresolved_complaints: np.ndarray,
    total_failed_tx: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Forward causal logistic model for customer churn (~20-21% churn rate).
    Combines demographic risk, account structure, behavioral decline, and
    service friction with natural stochastic noise so ML models learn genuine
    patterns without artificial data leakage.
    """
    age = customers_df["age"].to_numpy()
    active = customers_df["active_member"].to_numpy()
    products = customers_df["products_number"].to_numpy()
    country = customers_df["country"].to_numpy()
    balance = customers_df["balance"].to_numpy()
    credit_score = customers_df["credit_score"].to_numpy()

    # Log-odds score
    logit = (
        -2.55
        + 0.055 * (age - 39.0)
        - 0.0012 * np.maximum(age - 62.0, 0.0) ** 2
        - 0.85 * active
        + 0.45 * (country == "Germany")
        - 0.55 * (products == 2)
        + 1.55 * (products >= 3)
        + 0.22 * (balance > 100_000.0)
        - 0.0018 * (credit_score - 650.0)
        + 1.65 * np.clip(1.0 - q4_vs_q3_tx_ratio, -0.5, 1.0)
        + 0.42 * np.minimum(total_complaints, 4)
        + 0.75 * np.minimum(unresolved_complaints, 3)
        + 0.08 * np.minimum(total_failed_tx, 6)
        + rng.normal(0.0, 0.55, size=len(customers_df))
    )
    churn_prob = _sigmoid(logit)
    return (rng.random(len(customers_df)) < churn_prob).astype(int)


def inject_raw_defects(
    customers_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    complaints_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Inject controlled, realistic ingestion defects (~1-3%) across all three raw tables
    for Module 3 (Data Cleaning), including invalid ages, negative balances, missing values,
    inconsistent categories, outliers, and duplicates.
    """
    defect_log: dict = {}

    # --- 1. Customers Raw Defects ---
    cust = customers_df.copy()
    cust["credit_score"] = cust["credit_score"].astype(float)
    n_p = len(cust)

    # 0.4% invalid age (negative, under-18, or >110)
    bad_age_idx = rng.choice(n_p, size=int(0.004 * n_p), replace=False)
    half_a = len(bad_age_idx) // 2
    cust.loc[bad_age_idx[:half_a], "age"] = rng.choice([-5, 0, 8, 12, 15], size=half_a)
    cust.loc[bad_age_idx[half_a:], "age"] = rng.integers(115, 155, size=len(bad_age_idx) - half_a)

    # 0.5% negative balance (sign/overdraft ETL glitch)
    pos_bal_idx = cust.index[cust["balance"] > 0].to_numpy()
    neg_bal_idx = rng.choice(pos_bal_idx, size=int(0.005 * n_p), replace=False)
    cust.loc[neg_bal_idx, "balance"] = -cust.loc[neg_bal_idx, "balance"]

    # 1.5% missing email
    miss_email_idx = rng.choice(n_p, size=int(0.015 * n_p), replace=False)
    cust.loc[miss_email_idx, "email"] = np.nan

    # 1.0% missing credit_score
    miss_cs_idx = rng.choice(n_p, size=int(0.010 * n_p), replace=False)
    cust.loc[miss_cs_idx, "credit_score"] = np.nan

    # 2.0% inconsistent preferred_channel formatting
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

    # 1.0% inconsistent country formatting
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

    # 0.5% duplicate customer rows
    dup_p_idx = rng.choice(n_p, size=int(0.005 * n_p), replace=False)
    cust = pd.concat([cust, cust.iloc[dup_p_idx]], ignore_index=True)

    defect_log["customers_raw"] = {
        "invalid_age": len(bad_age_idx),
        "negative_balance": len(neg_bal_idx),
        "missing_email": len(miss_email_idx),
        "missing_credit_score": len(miss_cs_idx),
        "inconsistent_preferred_channel": len(dirty_ch_idx),
        "inconsistent_country": len(dirty_ctry_idx),
        "duplicate_rows_added": len(dup_p_idx),
    }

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

    defect_log["monthly_behavior_raw"] = {
        "missing_app_login_count": len(miss_login_idx),
        "missing_tx_total_amount": len(miss_amt_idx),
        "negative_tx_total_amount": len(neg_amt_idx),
        "outlier_app_login_count": len(out_login_idx),
        "duplicate_rows_added": len(dup_m_idx),
    }

    # --- 3. Customer Complaints Raw Defects ---
    comp = complaints_df.copy()
    comp["satisfaction_score"] = comp["satisfaction_score"].astype(float)
    comp["resolution_days"] = comp["resolution_days"].astype(float)
    n_c = len(comp)

    miss_sat_idx = rng.choice(n_c, size=int(0.030 * n_c), replace=False)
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

    defect_log["customer_complaints_raw"] = {
        "missing_satisfaction_score": len(miss_sat_idx),
        "missing_resolution_days": len(miss_res_idx),
        "inconsistent_complaint_category": len(dirty_cat_idx),
        "invalid_resolution_days": len(bad_res_idx),
        "duplicate_rows_added": len(dup_c_idx),
    }

    return cust, mon, comp, defect_log


def main() -> None:
    RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print(f"[1/5] Generating {N_CUSTOMERS:,} standalone customer profiles from scratch ...")
    customers_df, channel_probs, latent_dissat = generate_customers_base(N_CUSTOMERS, rng)

    print("[2/5] Generating 12-month behavioral & transactional history (120,000 rows) ...")
    monthly_df, last_tx_dates, total_failed_tx, q4_vs_q3_ratio = generate_monthly_behavior(
        customers_df, channel_probs, latent_dissat, rng
    )
    customers_df["last_tx_date"] = last_tx_dates

    print("[3/5] Generating customer service complaint tickets ...")
    complaints_df, total_complaints, unresolved_complaints = generate_complaints(
        customers_df, total_failed_tx, latent_dissat, rng
    )
    print(f"      Generated {len(complaints_df):,} clean complaint tickets.")

    print("[4/5] Sampling forward causal churn labels ...")
    customers_df["churn"] = generate_churn_labels(
        customers_df,
        q4_vs_q3_ratio,
        total_complaints,
        unresolved_complaints,
        total_failed_tx,
        rng,
    )
    churn_rate = customers_df["churn"].mean() * 100
    print(f"      Generated churn rate: {churn_rate:.2f}% ({customers_df['churn'].sum():,} churned).")

    print("[5/5] Injecting realistic raw ingestion defects (1-3%) & saving CSVs ...")
    cust_raw, mon_raw, comp_raw, defect_log = inject_raw_defects(
        customers_df, monthly_df, complaints_df, rng
    )

    c_main_path = RAW_OUTPUT_DIR / "customers_raw.csv"
    m_path = RAW_OUTPUT_DIR / "monthly_behavior_raw.csv"
    t_path = RAW_OUTPUT_DIR / "customer_complaints_raw.csv"

    cust_raw.to_csv(c_main_path, index=False)
    mon_raw.to_csv(m_path, index=False)
    comp_raw.to_csv(t_path, index=False)

    print("\n=== Standalone Synthetic Generation Complete ===")
    for name, path, df in [
        ("customers_raw.csv", c_main_path, cust_raw),
        ("monthly_behavior_raw.csv", m_path, mon_raw),
        ("customer_complaints_raw.csv", t_path, comp_raw),
    ]:
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  - {name:30s} | {len(df):>7,} rows x {df.shape[1]:>2} cols | {size_mb:.2f} MB")

    print("\n=== Injected Raw Defects Summary (for Module 3 Data Cleaning) ===")
    for tbl, stats in defect_log.items():
        print(f"  [{tbl}]")
        for k, v in stats.items():
            print(f"    * {k}: {v:,}")


if __name__ == "__main__":
    main()
