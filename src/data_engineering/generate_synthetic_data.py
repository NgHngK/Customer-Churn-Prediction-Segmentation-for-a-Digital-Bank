"""
Module 1 — Standalone Synthetic Digital Bank Data Generator (v2 — Domain-Calibrated)
Digital Bank Customer Churn Prediction & Segmentation Project

Generates three normalized raw tables from scratch (`SEED = 42`):
  1. data/raw/customers_raw.csv            (10,000 customers + ~0.5% raw duplicates)
  2. data/raw/monthly_behavior_raw.csv     (up to 12 months per customer, ONLY >= account_open_date + ~0.4% raw duplicates)
  3. data/raw/customer_complaints_raw.csv  (support tickets strictly >= account_open_date + ~0.8% raw duplicates)

Key Domain & Statistical Calibrations (v2):
  1. Realistic EU Salary (3-Tier Mixture: Low 30% / Middle 55% / High 15%):
     Calibrated to Eurostat/OECD gross annual earnings for Germany (~€47k),
     France (~€40k), and Spain (~€31k), adjusted by career age curve.
  2. Causal Product Adoption (`products_number` in 1..4):
     Driven by income tier, tenure, age, and active status rather than random draws.
  3. Country-Specific 12-Month Seasonality:
     Distinct monthly curves for France (Soldes, Grandes Vacances, Rentree),
     Germany (Easter, Weihnachtsgeld Nov-Dec peak), and Spain (Reyes, Semana Santa,
     Paga extra de verano Jul-Aug, Navidad).
  4. Diverse Full-Year Behavioral Trajectories:
     Stable, Growing, Full-Year Gradual Decline, Mid-Year Drop (Q2-Q3),
     Late-Year Drop (H2), and Mid-Year Dip & Recovery (U-shaped).
  5. Monotonic Churn vs. Product Depth:
     Higher `products_number` = stronger ecosystem lock-in & switching cost = LOWER churn.
     Churn is defined operationally as Q1 2026 exit / 90-day inactivity, driven by
     full-year OLS activity trend slope, low activity, single-product status,
     unresolved complaints, and operational friction.
  6. Strict Temporal Integrity:
     Zero transactions and zero complaints before `account_open_date`.
     Opening-month activity is prorated by days active in that month.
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
# Configuration & Team Assumptions
# ---------------------------------------------------------------------------
SEED = 42
N_CUSTOMERS = 10_000
SNAPSHOT_DATE = date(2025, 12, 31)
START_2025 = date(2025, 1, 1)
MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

# Country-specific 12-month retail banking seasonality multipliers (mean ~ 1.00)
COUNTRY_SEASONALITY = {
    # France: Soldes d'hiver (Jan), Grandes Vacances (Jul-Aug), Rentree (Sep), Noel (Dec)
    "France": np.array(
        [1.04, 0.89, 0.96, 0.98, 1.00, 1.02, 1.07, 1.10, 1.05, 0.96, 1.01, 1.15],
        dtype=float,
    ),
    # Germany: Quiet Jan-Feb, Easter (Apr), steady summer, strong Weihnachtsgeld (Nov-Dec)
    "Germany": np.array(
        [0.88, 0.86, 0.97, 1.03, 1.01, 1.02, 1.04, 1.00, 0.98, 1.02, 1.13, 1.22],
        dtype=float,
    ),
    # Spain: Reyes/Rebajas (Jan), Semana Santa (Apr), Paga extra verano (Jul-Aug), Navidad (Dec)
    "Spain": np.array(
        [1.06, 0.88, 0.95, 1.05, 1.00, 1.03, 1.14, 1.15, 0.93, 0.96, 1.02, 1.17],
        dtype=float,
    ),
}

# Realistic gross annual salary (EUR) 3-tier log-normal medians by country
# Tiers: 0=Low (30%), 1=Middle (55%), 2=High (15%)
SALARY_TIER_PROBS = np.array([0.30, 0.55, 0.15])
SALARY_TIER_PARAMS = {
    # country: [(median_eur, sigma), ...] for [Low, Middle, High]
    "Germany": [(26_500, 0.16), (47_500, 0.20), (88_000, 0.26)],
    "France": [(22_500, 0.16), (40_000, 0.20), (76_000, 0.26)],
    "Spain": [(18_000, 0.16), (31_000, 0.20), (62_000, 0.26)],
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
    """Normalize accented European characters into clean ASCII email tokens."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", ".", ascii_only.lower()).strip(".")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _compute_normalized_ols_slope(values: np.ndarray, valid_mask: np.ndarray) -> float:
    """
    Compute OLS linear regression slope over active months, normalized by the
    customer's mean activity so trends are comparable across volume tiers.
    Returns 0.0 if fewer than 3 active months or zero mean.
    """
    idx = np.flatnonzero(valid_mask)
    if len(idx) < 3:
        return 0.0
    y = values[idx].astype(float)
    mean_y = y.mean()
    if mean_y <= 1e-6:
        return 0.0
    x = np.arange(len(idx), dtype=float)
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 1e-9:
        return 0.0
    slope = float(np.dot(x_centered, y - mean_y) / denom)
    # Normalized monthly relative slope (e.g., -0.05 means -5% of mean per month)
    return slope / mean_y


def generate_customers_base(
    n: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[date]]:
    """
    Generate standalone customer demographics, realistic 3-tier EU salary,
    income/tenure-linked product count, localized Faker identity, and channel affinities.
    """
    customer_ids = np.array([f"CUST-{100001 + i:06d}" for i in range(n)])
    countries = rng.choice(COUNTRIES, size=n, p=COUNTRY_PROBS)
    genders = rng.choice(["Male", "Female"], size=n, p=[0.52, 0.48])

    # Age: realistic adult banking distribution (18-85, mean ~39)
    age = np.clip(np.round(rng.normal(39.0, 11.5, size=n)), 18, 85).astype(int)

    # Tenure: 0-10 years, logically bounded by (age - 18)
    raw_tenure = rng.integers(0, 11, size=n)
    tenure = np.minimum(raw_tenure, age - 18)

    # Account open dates strictly aligned with tenure
    open_date_objs: list[date] = []
    day_offsets = rng.integers(0, 365, size=n)
    # For tenure == 0, opened between 35 and 350 days before 2025-12-31
    zero_tenure_offsets = rng.integers(35, 350, size=n)
    for i in range(n):
        t = int(tenure[i])
        days_ago = int(zero_tenure_offsets[i]) if t == 0 else t * 365 + int(day_offsets[i])
        open_date_objs.append(SNAPSHOT_DATE - timedelta(days=days_ago))
    open_dates = [d.isoformat() for d in open_date_objs]

    # Realistic 3-tier EU gross annual salary (Low / Middle / High) by country + age curve
    income_tier = rng.choice([0, 1, 2], size=n, p=SALARY_TIER_PROBS)
    # Young adults (<26) lean more toward Low tier; peak career (35-55) gets mild lift
    young_mask = age < 26
    income_tier = np.where(young_mask & (income_tier == 2) & (rng.random(n) < 0.70), 1, income_tier)
    income_tier = np.where(young_mask & (income_tier == 1) & (rng.random(n) < 0.40), 0, income_tier)

    estimated_salary = np.zeros(n, dtype=float)
    age_career_factor = 0.88 + 0.22 * np.exp(-((age - 46.0) / 15.0) ** 2)

    for c_name, tier_specs in SALARY_TIER_PARAMS.items():
        for t_idx, (med_sal, sig) in enumerate(tier_specs):
            mask = (countries == c_name) & (income_tier == t_idx)
            cnt = int(mask.sum())
            if cnt > 0:
                raw_sal = rng.lognormal(mean=np.log(med_sal), sigma=sig, size=cnt)
                estimated_salary[mask] = raw_sal * age_career_factor[mask]

    estimated_salary = np.round(np.clip(estimated_salary, 12_000.0, 165_000.0), 2)

    # Credit score (350-850): correlated with age, tenure, and salary
    cs_mean = (
        610.0
        + 0.70 * (age - 39.0)
        + 4.0 * tenure
        + 0.0008 * (estimated_salary - 42_000.0)
    )
    credit_score = np.clip(np.round(cs_mean + rng.normal(0.0, 82.0, size=n)), 350, 850).astype(int)

    # Active member flag (~56% active)
    act_prob = _sigmoid(0.22 - 0.012 * np.maximum(age - 55, 0) + 0.05 * tenure)
    active_member = (rng.random(n) < act_prob).astype(int)

    # Causal Product Adoption (`products_number` in 1..4) driven by salary, tenure, active_member
    sal_z = (np.log(estimated_salary) - np.log(40_000.0)) / 0.50
    ten_z = (tenure - 4.5) / 3.0
    prod_score = (
        0.70 * sal_z
        + 0.65 * ten_z
        + 0.35 * active_member
        + 0.15 * (credit_score > 650)
        + rng.normal(0.0, 0.90, size=n)
    )
    # Ordered thresholds -> realistic distribution (~45% 1 SP, ~35% 2 SP, ~15% 3 SP, ~5% 4 SP)
    products_number = np.ones(n, dtype=int)
    products_number = np.where(prod_score > 0.15, 2, products_number)
    products_number = np.where(prod_score > 1.25, 3, products_number)
    products_number = np.where(prod_score > 2.15, 4, products_number)

    # Balance (EUR): calibrated realistically to EU retail savings (~25-30% near-zero checking)
    has_savings_prob = _sigmoid(
        0.55 + 0.45 * sal_z + 0.25 * ten_z + 0.30 * (products_number >= 2) + 0.45 * (countries == "Germany")
    )
    has_savings = rng.random(n) < has_savings_prob
    bal_mean = 4_500.0 + 0.55 * estimated_salary + 1_100.0 * tenure + 2_500.0 * (products_number - 1)
    pos_balance = np.clip(bal_mean * rng.lognormal(0.0, 0.55, size=n), 250.0, 220_000.0)
    balance = np.where(has_savings, np.round(pos_balance, 2), 0.0)

    # Credit card ownership (correlated with credit_score, salary, products_number)
    cc_prob = _sigmoid(
        -0.15 + 0.004 * (credit_score - 610) + 0.35 * sal_z + 0.40 * (products_number >= 2)
    )
    credit_card = (rng.random(n) < cc_prob).astype(int)

    # Localized Faker names & emails
    fakers = {
        "France": Faker("fr_FR"),
        "Germany": Faker("de_DE"),
        "Spain": Faker("es_ES"),
    }
    for idx, fk in enumerate(fakers.values()):
        fk.seed_instance(SEED + idx)

    full_names: list[str] = []
    emails: list[str] = []
    for i in range(n):
        c = countries[i]
        fk = fakers[c]
        first = fk.first_name_male() if genders[i] == "Male" else fk.first_name_female()
        last = fk.last_name()
        full_names.append(f"{first} {last}")

        domain = EMAIL_DOMAINS[c][rng.integers(0, len(EMAIL_DOMAINS[c]))]
        suffix = customer_ids[i][-3:]
        emails.append(f"{_slugify(first)}.{_slugify(last)}{suffix}@{domain}")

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

    # Latent dissatisfaction (lower for multi-product loyalists & active members)
    latent_dissatisfaction = (
        rng.normal(0.0, 1.0, size=n)
        + 0.45 * (active_member == 0)
        - 0.28 * (products_number - 1)
        + 0.15 * (countries == "Germany")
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
    return customers_df, channel_probs, latent_dissatisfaction, open_date_objs


def generate_monthly_behavior(
    customers_df: pd.DataFrame,
    channel_probs: np.ndarray,
    latent_dissatisfaction: np.ndarray,
    open_date_objs: list[date],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate up to 12 months (2025-01 to 2025-12) of transactional & app engagement data,
    strictly respecting `account_open_date` (no rows before account opening), with
    country-specific seasonality and diverse full-year behavioral trajectories.

    Returns:
      - monthly_df (clean rows only for open months)
      - last_tx_dates (length N, strictly >= account_open_date)
      - total_failed_tx (length N)
      - tx_ols_slopes (length N, normalized full-year OLS slope)
      - login_ols_slopes (length N, normalized full-year OLS slope)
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

    # Build country-specific seasonality matrix (N, 12)
    season_mat = np.zeros((n, m), dtype=float)
    for c_name, curve in COUNTRY_SEASONALITY.items():
        season_mat[countries == c_name] = curve

    # Build open-month mask & opening-month proration factor (N, 12)
    open_mask = np.ones((n, m), dtype=bool)
    prorate_mat = np.ones((n, m), dtype=float)
    for i, od in enumerate(open_date_objs):
        if od >= START_2025:
            open_m_idx = od.month - 1  # 0..11
            if open_m_idx > 0:
                open_mask[i, :open_m_idx] = False
                prorate_mat[i, :open_m_idx] = 0.0
            days_in_m = MONTH_DAYS[open_m_idx]
            days_active = max(1, days_in_m - od.day + 1)
            prorate_mat[i, open_m_idx] = days_active / days_in_m

    # Latent customer engagement heterogeneity (creates natural RFM segments)
    engagement_factor = rng.lognormal(mean=0.0, sigma=0.36, size=n)

    base_tx_rate = np.where(active == 1, 14.0, 6.0)
    base_tx_rate += np.where(balance > 0, 2.0, 0.0)
    base_tx_rate += 1.4 * (products - 1)
    base_tx_rate += np.where(credit_card == 1, 1.5, 0.0)
    base_tx_rate = base_tx_rate * engagement_factor

    mobile_affinity = channel_probs[:, 0]
    base_login_rate = np.where(active == 1, 24.0, 9.0) * (0.45 + 0.95 * mobile_affinity)
    base_login_rate = base_login_rate * rng.lognormal(mean=0.0, sigma=0.30, size=n)

    # Diverse full-year trajectory archetypes (captures mid-year drops, U-shaped dips, full-year decline)
    t_grid = np.linspace(0.0, 1.0, m)  # 0 in Jan .. 1 in Dec
    trend_matrix = np.ones((n, m), dtype=float)

    decline_prob = _sigmoid(-1.35 + 0.85 * latent_dissatisfaction)
    u_traj = rng.random(n)

    # Split declining customers into 3 distinct realistic patterns:
    #   1) Full-year gradual decline (35% of decliners)
    #   2) Mid-year sharp drop starting Q2-Q3 (35% of decliners)
    #   3) Late-year H2 drop (30% of decliners)
    full_yr_decline = u_traj < (decline_prob * 0.35)
    mid_yr_drop = (u_traj >= (decline_prob * 0.35)) & (u_traj < (decline_prob * 0.70))
    h2_drop = (u_traj >= (decline_prob * 0.70)) & (u_traj < decline_prob)

    # Non-declining customers: Growing (15%), U-shaped mid-year dip & recovery (12%), Stable (rest)
    non_dec = u_traj >= decline_prob
    u_nd = rng.random(n)
    growing = non_dec & (u_nd < 0.15)
    u_shaped_dip = non_dec & (u_nd >= 0.15) & (u_nd < 0.27)

    if full_yr_decline.any():
        drop = rng.uniform(0.35, 0.72, size=full_yr_decline.sum())[:, None]
        trend_matrix[full_yr_decline] = 1.0 - drop * t_grid[None, :]

    if mid_yr_drop.any():
        k = mid_yr_drop.sum()
        onset = rng.uniform(0.25, 0.55, size=k)[:, None]  # starts Apr-Jul
        drop = rng.uniform(0.40, 0.78, size=k)[:, None]
        ramp = np.clip((t_grid[None, :] - onset) / 0.25, 0.0, 1.0)
        trend_matrix[mid_yr_drop] = 1.0 - drop * ramp

    if h2_drop.any():
        drop = rng.uniform(0.35, 0.75, size=h2_drop.sum())[:, None]
        h2_ramp = np.clip((t_grid - 0.50) / 0.50, 0.0, 1.0)
        trend_matrix[h2_drop] = 1.0 - drop * (h2_ramp[None, :] ** 1.2)

    if growing.any():
        lift = rng.uniform(0.18, 0.50, size=growing.sum())[:, None]
        trend_matrix[growing] = 1.0 + lift * t_grid[None, :]

    if u_shaped_dip.any():
        k = u_shaped_dip.sum()
        dip_center = rng.uniform(0.35, 0.65, size=k)[:, None]
        dip_depth = rng.uniform(0.25, 0.50, size=k)[:, None]
        bell = np.exp(-((t_grid[None, :] - dip_center) / 0.16) ** 2)
        trend_matrix[u_shaped_dip] = 1.0 - dip_depth * bell

    # Monthly transaction count (strictly 0 for pre-open months)
    lambda_tx = np.clip(base_tx_rate[:, None] * season_mat * trend_matrix * prorate_mat, 0.0, 120.0)
    tx_count = np.where(open_mask, rng.poisson(np.maximum(lambda_tx, 0.0)), 0)

    # Monthly spend (EUR) scaled realistically to EU salary & balance
    base_ticket = 28.0 + 0.0012 * salary + 0.0005 * balance
    monthly_ticket = base_ticket[:, None] * rng.lognormal(mean=0.0, sigma=0.28, size=(n, m))
    tx_total_amount = np.where(tx_count > 0, np.round(tx_count * monthly_ticket, 2), 0.0)

    # Monthly app logins (strictly 0 for pre-open months)
    lambda_login = np.clip(base_login_rate[:, None] * season_mat * trend_matrix * prorate_mat, 0.0, 150.0)
    app_login_count = np.where(open_mask, rng.poisson(np.maximum(lambda_login, 0.0)), 0)

    # Channel split via sequential binomials
    p_mob = np.repeat(channel_probs[:, 0:1], m, axis=1)
    p_atm = np.repeat(channel_probs[:, 1:2], m, axis=1)
    p_rem = np.clip(1.0 - p_mob, 1e-6, 1.0)
    p_atm_given_not_mob = np.clip(p_atm / p_rem, 0.0, 1.0)

    mobile_tx_count = rng.binomial(tx_count, p_mob)
    rem_tx = tx_count - mobile_tx_count
    atm_tx_count = rng.binomial(rem_tx, p_atm_given_not_mob)
    branch_tx_count = rem_tx - atm_tx_count

    # Failed transactions (operational friction independent of product penalty)
    fail_prob = np.clip(0.011 + 0.010 * (latent_dissatisfaction > 0.8), 0.005, 0.05)
    failed_tx_count = rng.binomial(tx_count, fail_prob[:, None])

    # Compute consistent last_tx_date (>= account_open_date) & full-year OLS slopes
    last_tx_dates: list[str] = []
    tx_ols_slopes = np.zeros(n, dtype=float)
    login_ols_slopes = np.zeros(n, dtype=float)

    for i in range(n):
        od = open_date_objs[i]
        tx_ols_slopes[i] = _compute_normalized_ols_slope(tx_count[i], open_mask[i])
        login_ols_slopes[i] = _compute_normalized_ols_slope(app_login_count[i], open_mask[i])

        active_months = np.flatnonzero((tx_count[i] > 0) & open_mask[i])
        if len(active_months) > 0:
            last_m_idx = int(active_months[-1])
            max_day = MONTH_DAYS[last_m_idx]
            min_day = od.day if (od.year == 2025 and (od.month - 1) == last_m_idx) else 1
            cnt = int(tx_count[i, last_m_idx])
            day_frac = rng.beta(a=max(1.0, min(cnt, 10) * 0.8), b=1.2)
            tx_day = int(np.clip(min_day + np.floor(day_frac * (max_day - min_day + 1)), min_day, max_day))
            last_tx_dates.append(f"2025-{last_m_idx + 1:02d}-{tx_day:02d}")
        else:
            # No tx in 2025: if opened in 2025, set to account_open_date (initial funding); else late 2024
            if od >= START_2025:
                last_tx_dates.append(od.isoformat())
            else:
                days_before = int(rng.integers(1, 90))
                fallback = max(od, date(2024, 12, 31) - timedelta(days=days_before))
                last_tx_dates.append(fallback.isoformat())

    # Assemble long-format DataFrame ONLY for valid open months (temporal integrity!)
    flat_mask = open_mask.ravel()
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

    total_failed_tx = failed_tx_count.sum(axis=1)
    return monthly_df, last_tx_dates, total_failed_tx, tx_ols_slopes, login_ols_slopes


def generate_complaints(
    customers_df: pd.DataFrame,
    total_failed_tx: np.ndarray,
    latent_dissatisfaction: np.ndarray,
    open_date_objs: list[date],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Generate customer service complaint tickets strictly within
    [max(2025-01-01, account_open_date), 2025-12-31].
    """
    n = len(customers_df)
    customer_ids = customers_df["customer_id"].to_numpy()

    # Exposure fraction of 2025 that customer was active at the bank
    exposure = np.array(
        [
            max(1, (SNAPSHOT_DATE - max(START_2025, od)).days + 1) / 365.0
            for od in open_date_objs
        ],
        dtype=float,
    )

    lam = (
        0.24
        + 0.45 * np.maximum(latent_dissatisfaction, 0.0)
        + np.minimum(total_failed_tx * 0.05, 0.35)
    ) * exposure
    n_complaints = rng.poisson(lam)
    total_tickets = int(n_complaints.sum())

    ticket_cust_idx = np.repeat(np.arange(n), n_complaints)
    ticket_customer_ids = customer_ids[ticket_cust_idx]
    ticket_dissat = latent_dissatisfaction[ticket_cust_idx]

    # Sample complaint_date strictly between max(2025-01-01, open_date) and 2025-12-31
    complaint_dates: list[str] = []
    for k in range(total_tickets):
        ci = int(ticket_cust_idx[k])
        earliest = max(START_2025, open_date_objs[ci])
        span_days = (SNAPSHOT_DATE - earliest).days
        if span_days <= 0:
            complaint_dates.append(SNAPSHOT_DATE.isoformat())
        else:
            if ticket_dissat[k] > 0.7:
                offset = int(np.clip(rng.beta(1.5, 1.0) * span_days, 0, span_days))
            else:
                offset = int(rng.integers(0, span_days + 1))
            complaint_dates.append((earliest + timedelta(days=offset)).isoformat())

    cat_probs = [0.22, 0.24, 0.18, 0.16, 0.12, 0.08]
    categories = rng.choice(COMPLAINT_CATEGORIES, size=total_tickets, p=cat_probs)

    sup_probs = [0.45, 0.28, 0.19, 0.08]
    support_channels = rng.choice(SUPPORT_CHANNELS, size=total_tickets, p=sup_probs)

    resolve_prob = _sigmoid(1.9 - 0.55 * np.maximum(ticket_dissat, 0.0))
    is_resolved = (rng.random(total_tickets) < resolve_prob).astype(int)

    res_scale = 2.3 + 1.5 * np.maximum(ticket_dissat, 0.0) + 4.5 * (1 - is_resolved)
    resolution_days = np.clip(np.round(rng.gamma(shape=1.6, scale=res_scale)).astype(int), 1, 35)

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
    tx_ols_slopes: np.ndarray,
    login_ols_slopes: np.ndarray,
    total_complaints: np.ndarray,
    unresolved_complaints: np.ndarray,
    total_failed_tx: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Forward causal logistic model for Q1 2026 churn (~18-20% overall churn rate).

    Key business logic:
      - More products (`products_number`) MONOTONICALLY REDUCES churn (higher switching cost).
      - Longer `tenure` & `active_member == 1` reduce churn.
      - Negative full-year OLS activity/login slope (declining engagement) strongly raises churn.
      - Unresolved complaints & failed transactions raise churn.
      - Natural Gaussian noise (`sd = 0.55`) preserves realistic class overlap (no data leakage).
    """
    age = customers_df["age"].to_numpy()
    tenure = customers_df["tenure"].to_numpy()
    active = customers_df["active_member"].to_numpy()
    products = customers_df["products_number"].to_numpy()
    country = customers_df["country"].to_numpy()
    credit_score = customers_df["credit_score"].to_numpy()

    # Negative slope means declining engagement -> positive risk contribution
    tx_decline_risk = np.clip(-tx_ols_slopes, -0.10, 0.25)
    login_decline_risk = np.clip(-login_ols_slopes, -0.10, 0.25)

    logit = (
        -1.25
        + 0.032 * (age - 39.0)
        - 0.0010 * np.maximum(age - 62.0, 0.0) ** 2
        - 0.08 * tenure
        - 0.90 * active
        - 0.62 * (products - 1)  # Monotonic reduction: 1 SP highest churn -> 4 SP lowest churn
        + 0.30 * (country == "Germany")
        - 0.0018 * (credit_score - 620.0)
        + 8.5 * tx_decline_risk
        + 5.5 * login_decline_risk
        + 0.42 * np.minimum(total_complaints, 4)
        + 0.78 * np.minimum(unresolved_complaints, 3)
        + 0.07 * np.minimum(total_failed_tx, 6)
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
    Inject controlled raw ingestion defects (~1-3%) across all three raw tables
    for Module 3 (Data Cleaning) before/after documentation.
    """
    defect_log: dict = {}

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

    print(f"[1/5] Generating {N_CUSTOMERS:,} domain-calibrated EU customer profiles ...")
    customers_df, channel_probs, latent_dissat, open_date_objs = generate_customers_base(N_CUSTOMERS, rng)

    print("[2/5] Generating country-seasonal 12-month behavioral history (respecting open dates) ...")
    monthly_df, last_tx_dates, total_failed_tx, tx_ols_slopes, login_ols_slopes = generate_monthly_behavior(
        customers_df, channel_probs, latent_dissat, open_date_objs, rng
    )
    customers_df["last_tx_date"] = last_tx_dates

    print("[3/5] Generating customer service complaint tickets (strictly >= open dates) ...")
    complaints_df, total_complaints, unresolved_complaints = generate_complaints(
        customers_df, total_failed_tx, latent_dissat, open_date_objs, rng
    )
    print(f"      Generated {len(complaints_df):,} clean complaint tickets.")

    print("[4/5] Sampling forward causal Q1-2026 churn labels ...")
    customers_df["churn"] = generate_churn_labels(
        customers_df,
        tx_ols_slopes,
        login_ols_slopes,
        total_complaints,
        unresolved_complaints,
        total_failed_tx,
        rng,
    )
    churn_rate = customers_df["churn"].mean() * 100
    print(f"      Generated churn rate: {churn_rate:.2f}% ({customers_df['churn'].sum():,} churned).")

    # Strict temporal integrity check BEFORE defect injection
    open_ym = dict(zip(customers_df["customer_id"], customers_df["account_open_date"].str[:7]))
    open_dt = dict(zip(customers_df["customer_id"], customers_df["account_open_date"]))
    assert (monthly_df["year_month"] >= monthly_df["customer_id"].map(open_ym)).all(), "Temporal bug in monthly_behavior!"
    assert (customers_df["last_tx_date"] >= customers_df["account_open_date"]).all(), "Temporal bug in last_tx_date!"
    assert (complaints_df["complaint_date"] >= complaints_df["customer_id"].map(open_dt)).all(), "Temporal bug in complaints!"
    print("      Temporal integrity assertions: PASS (0 pre-open transactions/complaints).")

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

    print("\n=== Standalone Synthetic Generation (v2) Complete ===")
    for name, path, df in [
        ("customers_raw.csv", c_main_path, cust_raw),
        ("monthly_behavior_raw.csv", m_path, mon_raw),
        ("customer_complaints_raw.csv", t_path, comp_raw),
    ]:
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  - {name:30s} | {len(df):>7,} rows x {df.shape[1]:>2} cols | {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
