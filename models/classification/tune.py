from itertools import product
from pathlib import Path
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from model import TUNING_FILE, build
from validation import cross_validate

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

GRIDS = {
    'Logistic Regression': [{'C': c} for c in [.03, .1, 1, 10]],
    'Random Forest': [{'min_samples_leaf': leaf, 'max_features': share}
                      for leaf, share in product([2, 5, 10], ['sqrt', .3])],
    'XGBoost': [{'max_depth': depth, 'n_estimators': trees, 'learning_rate': rate,
                 'subsample': share, 'colsample_bytree': share}
                for depth, (trees, rate), share in product([3, 4, 5], [(180, .05), (300, .03)], [.8, 1.0])],
}


def main():
    df = pd.read_csv(ROOT / 'data/final/final_features.csv')
    train = df[df['split'] == 'train']
    columns = json.loads((HERE / 'selected_features.json').read_text())['Filtered']

    best, search = {}, []
    with threadpool_limits(limits=2):
        for name, grid in GRIDS.items():
            candidates = {i: build(name, params) for i, params in enumerate(grid)}
            scores = cross_validate(train, columns, candidates)
            for i, params in enumerate(grid):
                search.append({'model': name, 'params': params, 'cv_roc_auc': scores[i]['cv_roc_auc'],
                               'cv_roc_auc_se': scores[i]['cv_roc_auc_se'], 'cv_pr_auc': scores[i]['cv_pr_auc']})
            best[name] = grid[max(scores, key=lambda i: scores[i]['cv_roc_auc'])]

    TUNING_FILE.write_text(json.dumps({'features': 'Filtered', 'best': best, 'search': search}, indent=2),
                           encoding='utf-8')
    print(pd.DataFrame(search).sort_values('cv_roc_auc', ascending=False).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
