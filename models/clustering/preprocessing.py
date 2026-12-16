import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler


def preprocess(df, columns, method='log_clip', return_state=False):
    data = df[columns].copy()
    log_features = []
    clip_bounds = {}
    if method in ['log_clip', 'robust']:
        for c in columns:
            if data[c].min() >= 0 and data[c].skew() > 2:
                log_features.append(c)
                data[c] = np.log1p(data[c])
            if data[c].nunique() > 2:
                lower = data[c].quantile(.01)
                upper = data[c].quantile(.99)
                clip_bounds[c] = (lower, upper)
                data[c] = data[c].clip(lower, upper)

    imputer = SimpleImputer(strategy='median')
    data = imputer.fit_transform(data)
    if method == 'robust':
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()

    data = scaler.fit_transform(data)
    data = data.astype(np.float32)
    if return_state:
        state = {"numeric": columns, "log_features": log_features, "clip_bounds": clip_bounds,
                 "imputer": imputer, "scaler": scaler}
        return data, state
    return data
