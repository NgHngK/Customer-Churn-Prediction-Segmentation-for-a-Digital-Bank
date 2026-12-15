def profile_clusters(df, labels, columns):
    data = df.assign(cluster=labels)
    columns = list(dict.fromkeys(columns + ['age', 'balance', 'active_member', 'estimated_salary', 'recency_days', 'avg_monthly_tx_2025', 'avg_monthly_logins_2025', 'avg_monthly_complaints']))

    profiles = data.groupby('cluster')[columns].mean()
    profiles.insert(0, 'customers', data.groupby('cluster').size())

    profiles['share'] = profiles['customers'] / len(data)
    profiles['churn_rate'] = data.groupby('cluster')['churn'].mean()
    return profiles
