"""Simulated production batches for monitoring.

The bank has no data after the 2025 snapshot, so each month of 2026 is built
from the test customers (never used in training) and then changed by a business
scenario. The scenarios are team assumptions used to show how the monitoring
reacts. They are not forecasts.

Labels are kept from the test set except where a scenario changes them
(concept drift), so performance can be measured for every batch.
"""
import numpy as np
import pandas as pd

from core.features import INPUT_FIELDS

BATCH_SIZE = 1000
SEED = 2026

SCENARIOS = [
    ('2026-01', 'Baseline',
     'Test customers with no change. Expected result: no alert.'),
    ('2026-02', 'Seasonal dip',
     'Transactions and logins fall about 5% after the holidays. Expected result: no alert.'),
    ('2026-03', 'Competitor app launch',
     'A competitor launches a new app: logins fall 25%, mobile transactions 20%, '
     'and 15% of customers stop transacting for 2-4 months.'),
    ('2026-04', 'App outage and complaint spike',
     'A payment outage triples failed transactions. A quarter of customers file a new complaint '
     'and many complaints stay open longer with lower satisfaction.'),
    ('2026-05', 'Deposit rate war',
     'A competitor offers high deposit rates. Customers with large balances leave even when '
     'their behavior looks normal. Features barely change, but the churn pattern does (concept drift).'),
    ('2026-06', 'Competitor launch and rate war',
     'Both changes at once. Expected result: retraining is required.'),
]


def _scale_activity(df, factor, rng, customers=None):
    """Scale transaction counts and amounts and keep the totals consistent."""
    mask = np.ones(len(df), bool) if customers is None else customers
    f = np.where(mask, factor * rng.normal(1, 0.03, len(df)), 1.0)
    for column in ['mobile_tx_12m', 'atm_tx_12m', 'branch_tx_12m']:
        df[column] = np.round(df[column] * f).astype(int)
    df['tx_count_12m'] = df[['mobile_tx_12m', 'atm_tx_12m', 'branch_tx_12m']].sum(axis=1).clip(lower=1)
    df['failed_tx_12m'] = np.minimum(df['failed_tx_12m'], df['tx_count_12m'] - 1).clip(lower=0)
    df['successful_tx_12m'] = df['tx_count_12m'] - df['failed_tx_12m']
    df['tx_amount_12m'] = (df['tx_amount_12m'] * f).round(2)
    df['avg_monthly_tx_2025'] = (df['tx_count_12m'] / df['active_months_2025']).round(2)
    return df


def _competitor_launch(df, rng):
    df['avg_monthly_logins_2025'] = (df['avg_monthly_logins_2025'] * 0.75).round(2)
    df['login_trend_slope_12m'] = df['login_trend_slope_12m'] - 0.04
    mobile = df['mobile_tx_12m'].to_numpy()
    df['mobile_tx_12m'] = np.round(mobile * 0.8).astype(int)
    df = _scale_activity(df, 1.0, rng)
    stopped = rng.random(len(df)) < 0.15
    df.loc[stopped, 'recency_days'] = rng.integers(60, 120, stopped.sum())
    df = _scale_activity(df, 0.7, rng, stopped)
    df.loc[stopped, 'tx_trend_slope_12m'] = df.loc[stopped, 'tx_trend_slope_12m'] - 0.06
    return df


def _outage(df, rng):
    df['failed_tx_12m'] = np.minimum(df['failed_tx_12m'] * 3 + rng.poisson(2, len(df)),
                                     df['tx_count_12m'] - 1)
    df['successful_tx_12m'] = df['tx_count_12m'] - df['failed_tx_12m']
    new = rng.random(len(df)) < 0.25
    still_open = new & (rng.random(len(df)) < 0.5)
    resolved = new & ~still_open
    df.loc[new, 'complaints_12m'] += 1
    df.loc[still_open, 'unresolved_complaints_12m'] += 1
    pending = pd.Series(rng.integers(5, 40, len(df)), index=df.index)
    df.loc[still_open, 'avg_pending_days'] = df.loc[still_open, 'avg_pending_days'].fillna(pending[still_open])
    slow = pd.Series(rng.integers(10, 30, len(df)), index=df.index)
    df.loc[resolved, 'avg_resolution_days'] = df.loc[resolved, 'avg_resolution_days'].fillna(0) + slow[resolved]
    df.loc[resolved, 'avg_csat_score'] = np.clip(df.loc[resolved, 'avg_csat_score'].fillna(3) - 1.5, 1, 5)
    return df


def _rate_war(df, rng):
    rich_stayers = (df['balance'] > 100_000) & (df['churn'] == 0)
    leave = rich_stayers & (rng.random(len(df)) < 0.30)
    df.loc[leave, 'churn'] = 1
    # A few churners are won back by the bank's own offers
    back = (df['churn'] == 1) & (df['balance'] < 20_000) & (rng.random(len(df)) < 0.20)
    df.loc[back, 'churn'] = 0
    df['net_cashflow_12m'] = (df['net_cashflow_12m'] - rng.normal(500, 300, len(df)) * (df['balance'] > 100_000)).round(2)
    return df


def build_batches(test: pd.DataFrame):
    """Return a list of (batch_id, name, description, DataFrame with INPUT_FIELDS + churn)."""
    rng = np.random.default_rng(SEED)
    base = test[['customer_id'] + INPUT_FIELDS + ['churn']].reset_index(drop=True)
    batches = []
    for batch_id, name, description in SCENARIOS:
        df = base.sample(BATCH_SIZE, replace=True, random_state=int(rng.integers(1_000_000))).reset_index(drop=True)
        if name == 'Seasonal dip':
            df = _scale_activity(df, 0.95, rng)
            df['avg_monthly_logins_2025'] = (df['avg_monthly_logins_2025'] * 0.95).round(2)
        elif name == 'Competitor app launch':
            df = _competitor_launch(df, rng)
        elif name == 'App outage and complaint spike':
            df = _outage(df, rng)
        elif name == 'Deposit rate war':
            df = _rate_war(df, rng)
        elif name == 'Competitor launch and rate war':
            df = _rate_war(_competitor_launch(df, rng), rng)
        batches.append((batch_id, name, description, df))
    return batches
