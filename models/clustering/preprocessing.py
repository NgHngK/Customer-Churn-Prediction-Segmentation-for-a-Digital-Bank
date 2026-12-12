import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler

baseline_features = ['credit_score', 'tenure', 'balance', 'products_number', 'estimated_salary', 'credit_card', 'active_member']
features = ['recency_days', 'avg_monthly_tx_2025', 'avg_monthly_amount_2025', 'avg_monthly_logins_2025', 'mobile_tx_share', 'tx_trend_slope_12m', 'avg_monthly_complaints']


def preprocess(df, method='log_clip', return_features=False):
    if method == 'baseline':
        selected_data = df[baseline_features].copy()
    else:
        selected_data = df[features].copy()

        # Không giao dịch trong kỳ quan sát, recency chưa xác định
        selected_data['recency_days'] = selected_data['recency_days'].fillna(df['active_months_2025'] * 31)

        # Thiếu lịch sử để tính trend không đồng nghĩa với decline
        selected_data['tx_trend_slope_12m'] = selected_data['tx_trend_slope_12m'].fillna(selected_data['tx_trend_slope_12m'].median())

        if method in ['log_clip', 'robust']:
            for column in ['recency_days', 'avg_monthly_tx_2025', 'avg_monthly_amount_2025', 'avg_monthly_logins_2025', 'avg_monthly_complaints']:
                selected_data[column] = np.log1p(selected_data[column])
            # Giới hạn ảnh hưởng tail lên khoảng cách, không xóa khách hàng
            for column in ['recency_days', 'avg_monthly_tx_2025', 'avg_monthly_amount_2025', 'avg_monthly_logins_2025', 'tx_trend_slope_12m', 'avg_monthly_complaints']:
                selected_data[column] = selected_data[column].clip(selected_data[column].quantile(.01), selected_data[column].quantile(.99))

    if method == 'robust':
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()

    processed_data = scaler.fit_transform(selected_data).astype(np.float32)

    if method != 'baseline':
        # Frequency và monetary có correlation cao, giảm trọng số chung
        processed_data[:, 1:3] /= np.sqrt(2)

    if return_features:
        return processed_data, selected_data.columns.tolist()

    return processed_data
