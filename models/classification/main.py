from pathlib import Path
import json
import sys

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from preprocessing import preprocess
from model import models
from evaluation import evaluate
from visualization import visualize

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))
from checkpoint_utils import run_directory, save_checkpoint, load_checkpoint, save_best, slug

EXPERIMENTS = [
    ('Kaggle', 'Kaggle', None),
    ('Synthetic', 'Synthetic', None),
    ('Merged', 'Merged', None),
    ('Merged PCA 90%', 'Merged', .90),
    ('Merged PCA 95%', 'Merged', .95),
    ('Filtered', 'Filtered', None),
    ('Selected', 'Selected', None),
    ('Selected PCA 90%', 'Selected', .90),
]


def run_experiment(train, test, columns, label, target, folder):
    X_train, X_test, names, state = preprocess(train[columns], test[columns], return_state=True)
    pca = None
    variance = 1.0

    if target is not None:
        pca = PCA(n_components=target, svd_solver='full')
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)
        variance = pca.explained_variance_ratio_.sum()

    y_train = train['churn']
    y_test = test['churn']
    weights = compute_sample_weight('balanced', y_train)

    rows = []

    for name, model in models().items():
        path = folder / slug(label) / (slug(name) + '.joblib')
        if path.exists():
            rows.append(load_checkpoint(path)['metrics'])
            print('Resumed:', label, name, flush=True)
            continue

        model.fit(X_train, y_train, sample_weight=weights)

        metrics = evaluate(model, X_test, y_test)
        metrics['dataset'] = label
        metrics['model'] = name
        metrics['features'] = len(columns)
        metrics['encoded_features'] = len(names)
        metrics['input_dimensions'] = X_train.shape[1]
        metrics['pca_target'] = target
        metrics['variance_retained'] = variance
        checkpoint = {'task': 'classification', 'model': model, 'features': columns,
                      'preprocessing': state, 'pca': pca, 'metrics': metrics,
                      'encoded_feature_names': names}
        save_checkpoint(path, checkpoint)
        rows.append(metrics)

    print(label, 'dimensions:', X_train.shape[1], flush=True)
    return rows


def main():
    dataset = ROOT / 'data/final/final_features.csv'
    folder = run_directory(HERE, dataset)
    df = pd.read_csv(dataset)
    sets = json.loads((HERE / 'selected_features.json').read_text())

    train = df[df['split'] == 'train']
    test = df[df['split'] == 'test']

    rows = []

    with threadpool_limits(limits=2):
        for label, source, target in EXPERIMENTS:
            rows.extend(run_experiment(train, test, sets[source], label, target, folder))

    results = pd.DataFrame(rows)
    results.to_json(HERE / 'results_classification.json', orient='records', indent=2)
    print(results.round(4).to_string(index=False))

    best = results.sort_values(['roc_auc', 'pr_auc'], ascending=False).iloc[0]
    path = folder / slug(best['dataset']) / (slug(best['model']) + '.joblib')
    save_best(HERE, folder, path, load_checkpoint(path))

    visualize(results, HERE / 'classification_metrics.png')
    return results


if __name__ == '__main__':
    main()
