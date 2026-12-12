import pandas as pd

from preprocessing import features


def profile_clusters(df, labels):
    df['cluster'] = labels
    profile_columns = features + ['balance', 'age', 'products_number', 'active_member', 'estimated_salary']

    profiles = df.groupby('cluster')[profile_columns].mean()
    profiles.insert(0, 'customers', df.groupby('cluster').size())

    profiles['share'] = profiles['customers']/len(df)
    profiles['churn_rate'] = df.groupby('cluster')['churn'].mean()

    # Đặt persona theo khác biệt nổi bật so với toàn bộ khách hàng
    names = {
        'recency_days':('Recent', 'Less recent'),
        'avg_monthly_tx_2025':('Low transaction', 'Frequent transaction'),
        'avg_monthly_amount_2025':('Low spend', 'High spend'),
        'avg_monthly_logins_2025':('Low app engagement', 'High app engagement'),
        'mobile_tx_share':('Branch / ATM oriented', 'Mobile oriented'),
        'tx_trend_slope_12m':('Declining activity', 'Growing activity'),
        'avg_monthly_complaints':('Few complaints', 'Frequent complaints'),
    }

    z = (profiles[features]-df[features].mean())/df[features].std().replace(0, 1)

    personas = {}
    for cluster, row in z.iterrows():
        top = row.abs().sort_values(ascending=False).index[:2]
        parts = []

        for feature in top:
            parts.append(names[feature][int(row[feature]>0)])

        personas[cluster] = ' / '.join(parts)

    profiles['persona'] = pd.Series(personas)
    df['persona'] = df['cluster'].map(personas)

    return profiles
