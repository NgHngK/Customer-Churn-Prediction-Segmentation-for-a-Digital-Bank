import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from evaluation import evaluate
from preprocessing import preprocess

FOLDS = 5


def cross_validate(train, columns, candidates, target=None):
    scores = {name: [] for name in candidates}
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=42)

    for fit_rows, val_rows in folds.split(train, train['churn']):
        fit, val = train.iloc[fit_rows], train.iloc[val_rows]
        X_fit, X_val, _ = preprocess(fit[columns], val[columns])
        if target is not None:
            pca = PCA(n_components=target, svd_solver='full')
            X_fit = pca.fit_transform(X_fit)
            X_val = pca.transform(X_val)

        weights = compute_sample_weight('balanced', fit['churn'])
        for name, model in candidates.items():
            model = clone(model).fit(X_fit, fit['churn'], sample_weight=weights)
            scores[name].append(evaluate(model, X_val, val['churn']))

    summary = {}
    for name, rows in scores.items():
        rows = pd.DataFrame(rows)
        summary[name] = {f'cv_{metric}': value for metric, value in rows.mean().items()}
        summary[name]['cv_roc_auc_se'] = rows['roc_auc'].std(ddof=1) / np.sqrt(FOLDS)
    return summary


def select(results):
    best = results.loc[results['cv_roc_auc'].idxmax()]
    close = results[results['cv_roc_auc'] >= best['cv_roc_auc'] - best['cv_roc_auc_se']]
    return close.sort_values(['features', 'cv_roc_auc'], ascending=[True, False]).index[0]
