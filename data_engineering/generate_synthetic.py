"""
Generate 2025 behavior for the 10,000 customers of the Kaggle churn dataset.

Adapted from Son's standalone generator (generate_synthetic_data.py, branch
feature/data-engineering). Differences:
  1. Customer profiles and churn labels come from Kaggle and are never modified.
  2. Balances are computed backwards from December 2025, so the December
     ending balance equals the Kaggle balance.
  3. Churn is an input. It shifts a hidden dissatisfaction score, and only that
     score influences behavior, so no field copies the label directly.
  4. Some inactive members become dormant (no transactions until the snapshot).
  5. Tickets that are not solved quickly usually take 36-120 days; few stay open.

Output (raw, with injected defects for the cleaning module), in data/synthetic_raw/:
  customer_profile_raw.csv, monthly_behavior_raw.csv, customer_complaints_raw.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
KAGGLE_PATH = ROOT / "data/kaggle/bank_customer_churn.csv"
OUTPUT_DIR = ROOT / "data/synthetic_raw"

SNAPSHOT = pd.Timestamp("2025-12-31")
MONTHS = np.array([f"2025-{m:02d}" for m in range(1, 13)])
MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
CHANNELS = np.array(["Mobile App", "ATM", "Branch"])

# Team assumptions
CHURN_SHIFT = 1.3          # dissatisfaction added for customers who churn in Q1 2026
INCOME_FLOOR = 12_000.0    # some Kaggle salaries are near 0; other income is assumed
NET_INCOME_SHARE = 0.72    # net share of gross salary
DORMANT_BASE, DORMANT_SLOPE = -2.35, 0.55  # log-odds that an inactive member becomes dormant, by dissatisfaction
NEVER_RESOLVED_SHARE = 0.15                # share of the slow tickets that are never resolved
MAX_RESOLUTION_DAYS = 120
MAX_SPEND_SHARE = 0.70     # average card and transfer spending cannot exceed this share of net income

SEASONALITY = {
    "France": [1.06, 0.91, 0.98, 0.99, 1.00, 1.00, 1.03, 1.06, 1.00, 0.91, 0.95, 1.09],
    "Germany": [0.92, 0.88, 1.01, 1.06, 1.02, 1.01, 1.02, 0.96, 0.95, 0.98, 1.07, 1.16],
    "Spain": [1.06, 0.89, 0.95, 1.05, 0.98, 1.00, 1.09, 1.08, 0.88, 0.90, 0.96, 1.10],
}
BONUS_MONTHS = {"Germany": {10: 1.25}, "Spain": {5: 1.35, 11: 1.35}, "France": {11: 1.15}}

COMPLAINT_CATEGORIES = ["App Bug", "Fee Dispute", "Card Issue", "Transfer Delay", "Account Access", "Product Terms"]
CATEGORY_PROBS = [0.22, 0.24, 0.18, 0.16, 0.12, 0.08]
SUPPORT_CHANNELS = ["In-App Chat", "Phone", "Email", "Branch"]
SUPPORT_PROBS = [0.45, 0.28, 0.19, 0.08]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_open_dates(tenure, rng):
    """Opening date consistent with Kaggle tenure (completed years)."""
    n = len(tenure)
    days_ago = np.where(tenure == 0, rng.integers(15, 360, n), tenure * 365 + rng.integers(0, 365, n))
    return SNAPSHOT - pd.to_timedelta(days_ago, unit="D")


def make_channels(age, active, rng):
    """Channel probabilities by age and activity, tilted towards a preferred channel."""
    probs = np.select(
        [(age < 35)[:, None], (age <= 55)[:, None]],
        [np.array([[0.76, 0.17, 0.07]]), np.array([[0.56, 0.28, 0.16]])],
        default=np.array([[0.28, 0.36, 0.36]]),
    )
    probs = probs + np.where(active[:, None] == 1, [[0.08, -0.04, -0.04]], 0.0)
    probs = np.clip(probs + rng.normal(0, 0.04, probs.shape), 0.03, 0.95)
    probs /= probs.sum(axis=1, keepdims=True)
    preferred = np.minimum((rng.random(len(age))[:, None] > probs.cumsum(axis=1)).sum(axis=1), 2)
    return 0.65 * probs + 0.35 * np.eye(3)[preferred], CHANNELS[preferred]


def make_trajectories(dissatisfaction, rng):
    """Yearly activity pattern: gradual decline, sharp H2 decline, mid-year dip, growth or stable."""
    n = len(dissatisfaction)
    t = np.linspace(0, 1, 12)
    h2_ramp = np.clip((t - 0.35) / 0.65, 0, 1)
    trend = np.ones((n, 12))
    decline_prob = sigmoid(-1.30 + 0.90 * dissatisfaction)
    u, v = rng.random(n), rng.random(n)
    gradual = u < decline_prob / 2
    sharp = (u >= decline_prob / 2) & (u < decline_prob)
    dip = (u >= decline_prob) & (v < 0.16)
    growth = (u >= decline_prob) & (v >= 0.16) & (v < 0.34)

    def draw(mask, low, high):
        return rng.uniform(low, high, mask.sum())[:, None]

    trend[gradual] = 1 - draw(gradual, 0.30, 0.65) * t
    trend[sharp] = 1 - draw(sharp, 0.45, 0.80) * h2_ramp ** 1.3
    trend[dip] = 1 - draw(dip, 0.25, 0.50) * np.exp(-(((t - 0.5) / 0.18) ** 2))
    trend[growth] = 1 + draw(growth, 0.15, 0.45) * t
    return trend, gradual | sharp, h2_ramp


def make_dormancy(kaggle, dissatisfaction, rng):
    """Months without any use. Only inactive members with at least one year of tenure can become dormant.

    Dormancy starts between May and November and lasts until the snapshot. It depends on
    dissatisfaction, not on the label, so many dormant customers do not churn.
    """
    n = len(kaggle)
    eligible = ((kaggle["active_member"] == 0) & (kaggle["tenure"] >= 1)).to_numpy()
    becomes_dormant = eligible & (rng.random(n) < sigmoid(DORMANT_BASE + DORMANT_SLOPE * dissatisfaction))
    start = rng.integers(4, 11, n)
    dormant = becomes_dormant[:, None] & (np.arange(12) >= start[:, None])
    winding_down = becomes_dormant[:, None] & (np.arange(12) == start[:, None] - 1)
    return dormant, winding_down


def make_monthly(kaggle, open_dates, channel_probs, dissatisfaction, rng):
    n = len(kaggle)
    active, products = kaggle["active_member"].to_numpy(), kaggle["products_number"].to_numpy()
    country, final_balance = kaggle["country"].to_numpy(), kaggle["balance"].to_numpy()
    income = np.maximum(kaggle["estimated_salary"].to_numpy(), INCOME_FLOOR * rng.uniform(1.0, 1.5, n))
    zero_balance = final_balance == 0

    # Months before the account was opened do not exist; the opening month is prorated
    opened_2025 = open_dates.year == 2025
    start = np.where(opened_2025, open_dates.month - 1, 0)
    open_day = np.where(opened_2025, open_dates.day, 1)
    month = np.arange(12)
    exists = month >= start[:, None]
    proration = exists.astype(float)
    proration[np.arange(n), start] = (MONTH_DAYS[start] - open_day + 1) / MONTH_DAYS[start]

    season = np.array([SEASONALITY[c] for c in country])
    trend, declining, h2_ramp = make_trajectories(dissatisfaction, rng)
    dormant, winding_down = make_dormancy(kaggle, dissatisfaction, rng)
    trend = np.where(winding_down, 0.5 * trend, trend)
    tx_use = np.where(dormant, 0.0, 1.0)
    login_use = np.where(dormant, 0.08, 1.0)  # an occasional balance check

    # Transactions and logins
    tx_rate = (np.where(active == 1, 13.5, 5.5) + 2.0 * ~zero_balance + 1.5 * (products - 1)
               + 1.5 * kaggle["credit_card"].to_numpy()) * rng.lognormal(0, 0.36, n)
    tx = rng.poisson(np.clip(tx_rate[:, None] * season * trend * proration * tx_use, 0, 120))
    failed = rng.binomial(tx, np.where(dissatisfaction > 0.7, 0.020, 0.010)[:, None])
    login_rate = np.where(active == 1, 23.0, 8.5) * (0.45 + 0.95 * channel_probs[:, 0]) * rng.lognormal(0, 0.30, n)
    logins = rng.poisson(np.clip(login_rate[:, None] * season * trend * proration * login_use, 0, 150))
    mobile = rng.binomial(tx, channel_probs[:, [0]])
    atm = rng.binomial(tx - mobile, channel_probs[:, [1]] / channel_probs[:, 1:].sum(axis=1, keepdims=True))

    # Money: spending and income
    # Average spending is capped at a share of net income, so frequent low-income users make smaller payments
    net_income = income / 12 * NET_INCOME_SHARE
    ticket = np.minimum(28 + 0.0014 * income, MAX_SPEND_SHARE * net_income / tx_rate)[:, None]
    ticket = ticket * rng.lognormal(0, 0.28, (n, 12))
    spend = np.round((tx - failed) * ticket, 2)
    bonus = np.ones((n, 12))

    for name, months in BONUS_MONTHS.items():
        for index, factor in months.items():
            bonus[country == name, index] = factor
    inflow = (net_income[:, None] * bonus * np.clip(trend, 0.25, 1.35)
              * proration * rng.lognormal(0, 0.12, (n, 12)))
    # Zero-balance customers use a pass-through account: what comes in leaves the same month
    inflow[zero_balance] = (spend * rng.uniform(1.0, 1.08, (n, 12)))[zero_balance]
    inflow = np.round(np.where(dormant, 0.0, inflow), 2)  # income goes to another bank; the balance stays flat

    # Balance, computed backwards from the Kaggle balance
    saving_rate = np.clip(rng.normal(0.04, 0.10, n), -0.15, 0.30)[:, None] + rng.normal(0, 0.05, (n, 12))
    drawdown = np.where(declining, rng.uniform(0.02, 0.08, n), 0.0)[:, None] * h2_ramp * ~dormant
    ending, outflow = np.zeros((n, 12)), np.zeros((n, 12))
    end = final_balance.copy()

    for m in range(11, -1, -1):
        ending[:, m] = end
        planned_out = np.maximum(spend[:, m], inflow[:, m] * (1 - saving_rate[:, m]))
        previous = np.maximum((end - inflow[:, m] + planned_out) / (1 - drawdown[:, m]), 0)
        opening = opened_2025 & (start == m)
        previous = np.round(np.where(zero_balance | opening, 0, previous), 2)
        # The first month of a new account includes the opening deposit
        inflow[:, m] = np.where(opening & ~zero_balance, np.round(end + planned_out, 2), inflow[:, m])
        outflow[:, m] = np.round(previous + inflow[:, m] - end, 2)
        end = np.where(exists[:, m], previous, end)
    spend = np.minimum(spend, outflow)

    # Last successful transaction
    ok = (tx - failed) > 0
    last_month = np.where(ok.any(axis=1), 11 - ok[:, ::-1].argmax(axis=1), -1)
    first_day = np.where(last_month == start, open_day, 1)
    count = (tx - failed)[np.arange(n), last_month]
    fraction = rng.beta(np.maximum(1.0, np.minimum(count, 10) * 0.8), 1.2)
    day = np.round(first_day + fraction * (MONTH_DAYS[last_month] - first_day)).astype(int)
    last_tx = pd.Series(pd.to_datetime([f"2025-{m + 1:02d}-{d:02d}" if m >= 0 else None for m, d in zip(last_month, day)]))
    before_2025 = pd.Timestamp("2024-12-31") - pd.to_timedelta(rng.integers(1, 90, n), unit="D")
    fallback = pd.Series(np.where(opened_2025, open_dates, np.maximum(before_2025, open_dates)))
    last_tx = last_tx.fillna(fallback)

    keep = exists.ravel()
    monthly = pd.DataFrame({
        "customer_id": np.repeat(kaggle["customer_id"].to_numpy(), 12),
        "year_month": np.tile(MONTHS, n),
        "tx_count": tx.ravel(), "tx_total_amount": spend.ravel(), "app_login_count": logins.ravel(),
        "mobile_tx_count": mobile.ravel(), "atm_tx_count": atm.ravel(), "branch_tx_count": (tx - mobile - atm).ravel(),
        "failed_tx_count": failed.ravel(), "monthly_inflow": inflow.ravel(), "monthly_outflow": outflow.ravel(),
        "ending_balance": ending.ravel(),
    })[keep].reset_index(drop=True)
    return monthly, last_tx, failed, dormant, exists, proration, start, open_day


def make_complaints(customer_ids, failed, dormant, exists, proration, start, open_day, dissatisfaction, rng):
    """Tickets caused by dissatisfaction and by failed transactions this month or last month."""
    previous_failed = np.hstack([np.zeros((len(failed), 1)), failed[:, :-1]])
    unhappy = np.maximum(dissatisfaction, 0)
    rate = np.where(exists, (0.020 + 0.036 * unhappy)[:, None] * proration * np.where(dormant, 0.25, 1.0)
                    + 0.09 * failed + 0.04 * previous_failed, 0)
    counts = rng.poisson(rate)
    customer, month = [np.repeat(index.ravel(), counts.ravel()) for index in np.indices(counts.shape)]
    total, unhappy = len(customer), unhappy[customer]

    first_day = np.where(month == start[customer], open_day[customer], 1)
    day = rng.integers(first_day, MONTH_DAYS[month] + 1)
    dates = pd.to_datetime({"year": 2025, "month": month + 1, "day": day})
    days_left = (SNAPSHOT - dates).dt.days.to_numpy()

    # Most tickets are solved within days. The others are slow (36-120 days), and a few are never solved
    quick = rng.random(total) < sigmoid(1.9 - 0.55 * unhappy)
    would_resolve = quick | (rng.random(total) >= NEVER_RESOLVED_SHARE)
    quick_days = np.clip(np.round(rng.gamma(1.6, 2.3 + 1.5 * unhappy)), 1, 35)
    slow_days = np.clip(np.round(36 + rng.gamma(2.0, 15.0, total)), 36, MAX_RESOLUTION_DAYS)
    days = np.where(quick, quick_days, slow_days)
    resolved = would_resolve & (days <= days_left)
    score = np.clip(np.round(4.2 - 0.06 * np.minimum(days, 35) - 0.25 * unhappy + rng.normal(0, 0.75, total)), 1, 5)
    return pd.DataFrame({
        "ticket_id": [f"TKT-2025-{i + 1:06d}" for i in range(total)],
        "customer_id": customer_ids[customer],
        "complaint_date": dates.dt.strftime("%Y-%m-%d"),
        "complaint_category": rng.choice(COMPLAINT_CATEGORIES, total, p=CATEGORY_PROBS),
        "support_channel": rng.choice(SUPPORT_CHANNELS, total, p=SUPPORT_PROBS),
        "resolution_days": np.where(resolved, days, np.nan),
        "pending_days": np.where(resolved, np.nan, days_left),
        "is_resolved": resolved.astype(int),
        "satisfaction_score": np.where(resolved, score, np.nan),
    })


def inject_defects(extension, monthly, complaints, rng):
    """Add 0.2-2% raw defects to synthetic fields only; Kaggle columns stay untouched."""
    def pick(index, share):
        return rng.choice(index, max(1, int(share * len(index))), replace=False)

    def duplicate(frame, share):
        return pd.concat([frame, frame.loc[pick(frame.index, share)]], ignore_index=True)

    extension, monthly, complaints = extension.copy(), monthly.copy(), complaints.copy()
    variants = {"Mobile App": ["mobile_app", "MOBILE APP", "app"], "ATM": ["atm", "A.T.M."], "Branch": ["branch", "Branch "]}

    for i in pick(extension.index, 0.02):
        extension.at[i, "preferred_channel"] = rng.choice(variants[extension.at[i, "preferred_channel"]])

    monthly["app_login_count"] = monthly["app_login_count"].astype(float)
    monthly.loc[pick(monthly.index, 0.012), "app_login_count"] = np.nan
    outliers = pick(monthly.index[monthly["app_login_count"].notna()], 0.002)
    monthly.loc[outliers, "app_login_count"] = rng.integers(250, 601, len(outliers)).astype(float)
    monthly.loc[pick(monthly.index, 0.008), "tx_total_amount"] = np.nan
    monthly.loc[pick(monthly.index[monthly["tx_total_amount"] > 0], 0.003), "tx_total_amount"] *= -1

    resolved = complaints.index[complaints["is_resolved"] == 1]
    complaints.loc[pick(resolved, 0.030), "satisfaction_score"] = np.nan
    complaints.loc[pick(resolved, 0.015), "resolution_days"] = np.nan
    complaints.loc[pick(resolved, 0.005), "resolution_days"] *= -1
    dirty = pick(complaints.index, 0.02)
    complaints.loc[dirty, "complaint_category"] = complaints.loc[dirty, "complaint_category"].str.lower().str.replace(" ", "_")
    return duplicate(extension, 0.005), duplicate(monthly, 0.004), duplicate(complaints, 0.008)


def main():
    rng = np.random.default_rng(SEED)
    kaggle = pd.read_csv(KAGGLE_PATH)
    open_dates = make_open_dates(kaggle["tenure"].to_numpy(), rng)
    channel_probs, preferred = make_channels(kaggle["age"].to_numpy(), kaggle["active_member"].to_numpy(), rng)
    dissatisfaction = (rng.normal(0, 1, len(kaggle)) + 0.2 * (kaggle["active_member"].to_numpy() == 0)
                       + CHURN_SHIFT * kaggle["churn"].to_numpy())

    monthly, last_tx, failed, dormant, exists, proration, start, open_day = make_monthly(
        kaggle, open_dates, channel_probs, dissatisfaction, rng)
    complaints = make_complaints(kaggle["customer_id"].to_numpy(), failed, dormant, exists, proration, start,
                                 open_day, dissatisfaction, rng)
    extension = pd.DataFrame({
        "customer_id": kaggle["customer_id"],
        "account_open_date": open_dates.strftime("%Y-%m-%d"),
        "preferred_channel": preferred,
        "last_tx_date": last_tx.dt.strftime("%Y-%m-%d"),
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    names = ["customer_profile_raw.csv", "monthly_behavior_raw.csv", "customer_complaints_raw.csv"]

    for name, frame in zip(names, inject_defects(extension, monthly, complaints, rng)):
        frame.to_csv(OUTPUT_DIR / name, index=False)
        print(f"{name}: {frame.shape}")


if __name__ == "__main__":
    main()
