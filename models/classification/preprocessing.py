import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def scale_numeric(train, test):
    train = train.copy()
    test = test.copy()
    log_features = []
    for column in train:
        if train[column].min() >= 0 and train[column].skew() > 2:
            log_features.append(column)
            train[column] = np.log1p(train[column])
            test[column] = np.log1p(test[column].clip(lower=0))

    imputer = SimpleImputer(strategy='median', add_indicator=True)
    scaler = StandardScaler()
    X_train = imputer.fit_transform(train)
    X_test = imputer.transform(test)

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, imputer.get_feature_names_out().tolist(), imputer, scaler, log_features


def encode_categories(train, test):
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_train = encoder.fit_transform(train)
    X_test = encoder.transform(test)
    return X_train, X_test, encoder.get_feature_names_out().tolist(), encoder


def preprocess(train, test, return_state=False):
    numeric = train.select_dtypes(include='number').columns.tolist()
    categorical = []
    for column in train:
        if column not in numeric:
            categorical.append(column)

    train_parts = []
    test_parts = []
    names = []

    state = {"numeric": numeric, "categorical": categorical, "log_features": []}

    if numeric:
        a, b, columns, imputer, scaler, log_features = scale_numeric(train[numeric], test[numeric])
        state.update(imputer=imputer, scaler=scaler, log_features=log_features)
        train_parts.append(a)
        test_parts.append(b)
        names.extend(columns)

    if categorical:
        a, b, columns, encoder = encode_categories(train[categorical], test[categorical])
        state["encoder"] = encoder
        train_parts.append(a)
        test_parts.append(b)
        names.extend(columns)

    X_train = np.column_stack(train_parts)
    X_test = np.column_stack(test_parts)
    if return_state:
        return X_train, X_test, names, state
    return X_train, X_test, names
