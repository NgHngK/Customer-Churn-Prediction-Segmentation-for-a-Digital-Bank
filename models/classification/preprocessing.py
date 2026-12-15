import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def scale_numeric(train, test):
    train = train.copy()
    test = test.copy()
    for column in train:
        if train[column].min() >= 0 and train[column].skew() > 2:
            train[column] = np.log1p(train[column])
            test[column] = np.log1p(test[column].clip(lower=0))

    imputer = SimpleImputer(strategy='median', add_indicator=True)
    scaler = StandardScaler()
    X_train = imputer.fit_transform(train)
    X_test = imputer.transform(test)

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, imputer.get_feature_names_out().tolist()


def encode_categories(train, test):
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_train = encoder.fit_transform(train)
    X_test = encoder.transform(test)
    return X_train, X_test, encoder.get_feature_names_out().tolist()


def preprocess(train, test):
    numeric = train.select_dtypes(include='number').columns.tolist()
    categorical = []
    for column in train:
        if column not in numeric:
            categorical.append(column)

    train_parts = []
    test_parts = []
    names = []

    if numeric:
        a, b, columns = scale_numeric(train[numeric], test[numeric])
        train_parts.append(a)
        test_parts.append(b)
        names.extend(columns)

    if categorical:
        a, b, columns = encode_categories(train[categorical], test[categorical])
        train_parts.append(a)
        test_parts.append(b)
        names.extend(columns)

    X_train = np.column_stack(train_parts)
    X_test = np.column_stack(test_parts)
    return X_train, X_test, names
