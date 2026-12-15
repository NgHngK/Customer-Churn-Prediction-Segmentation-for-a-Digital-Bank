import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler


def preprocess(df, columns, method='log_clip'):
    data = df[columns].copy()
    if method in ['log_clip', 'robust']:
        for c in columns:
            if data[c].min() >= 0 and data[c].skew() > 2:
                data[c] = np.log1p(data[c])
            if data[c].nunique() > 2:
                lower = data[c].quantile(.01)
                upper = data[c].quantile(.99)
                data[c] = data[c].clip(lower, upper)

    data = SimpleImputer(strategy='median').fit_transform(data)
    if method == 'robust':
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()

    data = scaler.fit_transform(data)
    return data.astype(np.float32)
