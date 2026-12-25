"""Turn raw customer fields into the features the saved models expect.

The formulas are the same as in the team's feature engineering step and give
identical values on data/final/final_features.csv.
"""
import numpy as np
import pandas as pd

INCOME_FLOOR = 12_000

# Fields a client sends. Everything else the models use is derived below.
PROFILE_FIELDS = [
    'credit_score', 'country', 'gender', 'age', 'tenure', 'balance', 'products_number',
    'credit_card', 'active_member', 'estimated_salary',
]
BEHAVIOR_FIELDS = [
    'preferred_channel', 'recency_days', 'active_months_2025', 'tx_count_12m',
    'successful_tx_12m', 'tx_amount_12m', 'avg_monthly_tx_2025', 'avg_monthly_logins_2025',
    'mobile_tx_12m', 'atm_tx_12m', 'branch_tx_12m', 'failed_tx_12m', 'net_cashflow_12m',
    'has_sufficient_trend_history', 'tx_trend_slope_12m', 'login_trend_slope_12m', 'tx_cv_12m',
    'tx_q4_vs_q3_ratio', 'complaints_12m', 'unresolved_complaints_12m', 'avg_resolution_days',
    'avg_pending_days', 'avg_csat_score',
]
INPUT_FIELDS = PROFILE_FIELDS + BEHAVIOR_FIELDS

# May be empty: short history, no complaint, or no open complaint
OPTIONAL_FIELDS = [
    'tx_trend_slope_12m', 'login_trend_slope_12m', 'tx_cv_12m', 'tx_q4_vs_q3_ratio',
    'avg_resolution_days', 'avg_pending_days', 'avg_csat_score',
]
CATEGORICAL_FIELDS = ['country', 'gender', 'preferred_channel', 'age_group', 'product_group']


def _ratio(numerator, denominator):
    return numerator / denominator.replace(0, np.nan)


def derive_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered columns to a table of raw customer fields."""
    df = raw.copy()
    # JSON nulls arrive as None in object columns. The models need real numbers or NaN
    for column in df.columns:
        if column not in CATEGORICAL_FIELDS:
            df[column] = pd.to_numeric(df[column], errors='coerce')
    df['age_group'] = pd.cut(df['age'], [0, 29, 39, 49, 59, 120],
                             labels=['18-29', '30-39', '40-49', '50-59', '60+']).astype(str)
    df['product_group'] = df['products_number'].map({1: '1', 2: '2'}).fillna('3+')
    df['has_balance'] = (df['balance'] > 0).astype(int)
    df['balance_to_income'] = df['balance'] / df['estimated_salary'].clip(lower=INCOME_FLOOR)
    df['inactive_50_plus'] = ((df['age'] >= 50) & (df['active_member'] == 0)).astype(int)
    df['is_dormant'] = (df['recency_days'] > 60).astype(int)
    df['avg_payment'] = _ratio(df['tx_amount_12m'], df['successful_tx_12m'])
    # Rounded as in the team's data pipeline, so scores match the stored features
    df['avg_monthly_amount_2025'] = _ratio(df['tx_amount_12m'], df['active_months_2025']).round(2)
    df['avg_monthly_complaints'] = _ratio(df['complaints_12m'], df['active_months_2025']).round(4)
    df['mobile_tx_share'] = _ratio(df['mobile_tx_12m'], df['tx_count_12m']).round(3)
    df['failed_tx_rate'] = _ratio(df['failed_tx_12m'], df['tx_count_12m']).round(4)
    df['has_open_complaint'] = (df['unresolved_complaints_12m'] > 0).astype(int)
    return df
