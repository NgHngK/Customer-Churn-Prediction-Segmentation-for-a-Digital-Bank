import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


features = ['recency_days', 'avg_monthly_tx_2025', 'avg_monthly_amount_2025', 'avg_monthly_logins_2025', 'mobile_tx_share', 'tx_trend_slope_12m', 'avg_monthly_complaints']

base_features = ['credit_score', 'country', 'gender', 'age', 'tenure', 'balance', 'products_number', 'credit_card', 'active_member', 'estimated_salary']
behavior_features = features + ['failed_tx_rate', 'login_trend_slope_12m', 'has_sufficient_trend_history', 'avg_resolution_days', 'avg_pending_days', 'avg_csat_score', 'has_complaint_12m', 'has_csat_rating']

def scale_numeric(train, test):
    imputer = SimpleImputer(strategy='median', add_indicator=True)
    scaler = StandardScaler()

    train_data = imputer.fit_transform(train)
    test_data = imputer.transform(test)
    names = imputer.get_feature_names_out().tolist()

    train_data = scaler.fit_transform(train_data)
    test_data = scaler.transform(test_data)

    return train_data, test_data, names


def preprocess(train, test):
    log_columns = [c for c in ['recency_days', 'avg_monthly_tx_2025', 'avg_monthly_amount_2025', 'avg_monthly_logins_2025', 'avg_monthly_complaints', 'avg_resolution_days', 'avg_pending_days',] if c in train]

    numeric = [c for c in train.select_dtypes(include=np.number) if c not in log_columns]

    categorical = train.select_dtypes(exclude=np.number).columns.tolist()

    # Fit trên training set
    X_train, X_test, names = scale_numeric(train[numeric], test[numeric])

    if log_columns:
        log_train, log_test, log_names = scale_numeric(np.log1p(train[log_columns]), np.log1p(test[log_columns]))
        X_train = np.column_stack([X_train, log_train])
        X_test = np.column_stack([X_test, log_test])
        names += log_names

    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    cat_train = encoder.fit_transform(train[categorical])
    cat_test = encoder.transform(test[categorical])

    X_train = np.column_stack([X_train, cat_train])
    X_test = np.column_stack([X_test, cat_test])
    names += encoder.get_feature_names_out().tolist()

    return X_train, X_test, names
