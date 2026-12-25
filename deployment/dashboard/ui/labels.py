LABELS = {
    'credit_score': 'Credit score', 'country': 'Country', 'gender': 'Gender', 'age': 'Age',
    'tenure': 'Tenure (years)', 'balance': 'Balance (EUR)', 'products_number': 'Products held',
    'credit_card': 'Has credit card', 'active_member': 'Active member', 'estimated_salary': 'Estimated salary (EUR)',
    'preferred_channel': 'Preferred channel', 'recency_days': 'Days since last transaction',
    'active_months_2025': 'Active months in 2025', 'tx_count_12m': 'Transactions (12m)',
    'successful_tx_12m': 'Successful transactions (12m)', 'tx_amount_12m': 'Amount transacted (12m, EUR)',
    'avg_monthly_tx_2025': 'Transactions per month', 'avg_monthly_logins_2025': 'App logins per month',
    'mobile_tx_12m': 'Mobile transactions (12m)', 'atm_tx_12m': 'ATM transactions (12m)',
    'branch_tx_12m': 'Branch transactions (12m)', 'failed_tx_12m': 'Failed transactions (12m)',
    'net_cashflow_12m': 'Net cash flow (12m, EUR)', 'has_sufficient_trend_history': 'Has 3+ full months of history',
    'tx_trend_slope_12m': 'Transaction trend', 'login_trend_slope_12m': 'Login trend',
    'balance_trend_slope_12m': 'Balance trend', 'tx_cv_12m': 'Transaction volatility',
    'tx_q4_vs_q3_ratio': 'Q4 vs Q3 transactions', 'complaints_12m': 'Complaints (12m)',
    'unresolved_complaints_12m': 'Open complaints', 'avg_resolution_days': 'Days to resolve complaints',
    'avg_pending_days': 'Days complaints pending', 'avg_csat_score': 'Complaint satisfaction (1-5)',
    'mobile_tx_share': 'Mobile share of transactions', 'failed_tx_rate': 'Failed transaction rate',
    'avg_monthly_amount_2025': 'Amount per month (EUR)', 'avg_monthly_complaints': 'Complaints per month',
    'age_group': 'Age group', 'product_group': 'Product group', 'balance_to_income': 'Balance to income',
    'inactive_50_plus': 'Inactive and aged 50+', 'is_dormant': 'Dormant (60+ days)',
    'avg_payment': 'Average payment (EUR)', 'churn_score': 'Raw model score',
    'churn_probability': 'Churn probability',
}

STATUS_WORDS = {'OK': 'Healthy', 'WARNING': 'Watch', 'RETRAIN': 'Retrain', 'INSUFFICIENT_DATA': 'Not enough data'}
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
YES_NO = {'credit_card', 'active_member', 'has_sufficient_trend_history', 'inactive_50_plus', 'is_dormant'}
PLAIN_NUMBERS = {'age', 'tenure', 'credit_score', 'products_number'}


def label(name):
    return LABELS.get(name, name.replace('_', ' ').capitalize())


def value_text(name, value):
    if value is None:
        return '—'
    if name in YES_NO:
        return 'Yes' if value else 'No'
    if isinstance(value, float):
        if 0 < abs(value) < 0.1:
            return f'{value:.4f}'
        return f'{value:,.0f}' if abs(value) >= 1000 else f'{value:,.2f}'.rstrip('0').rstrip('.')
    if isinstance(value, int) and name not in PLAIN_NUMBERS:
        return f'{value:,}'
    return str(value)


def euro(value):
    sign = '−' if value < 0 else ''
    if abs(value) >= 1e6:
        return f'{sign}€{abs(value) / 1e6:,.2f}M'
    return f'{sign}€{abs(value):,.0f}'


def month(batch):
    year, number = batch.split('-')
    return f'{MONTHS[int(number) - 1]}\u00a0{year}'
