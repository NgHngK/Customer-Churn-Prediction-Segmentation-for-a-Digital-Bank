from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from preprocessing import preprocess
from model import models
from evaluation import evaluate
from validation import cross_validate, select
from visualization import visualize

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))
from checkpoint_utils import run_directory, save_checkpoint, load_checkpoint, save_best, slug
from inference import transform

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


def run_experiment(train, columns, label, target, folder):
    X_train, _, names, state = preprocess(train[columns], train[columns], return_state=True)
    pca = None
    variance = 1.0

    if target is not None:
        pca = PCA(n_components=target, svd_solver='full')
        X_train = pca.fit_transform(X_train)
        variance = pca.explained_variance_ratio_.sum()

    y_train = train['churn']
    weights = compute_sample_weight('balanced', y_train)

    rows = []
    candidates = models()
    missing = {name: model for name, model in candidates.items()
               if not (folder / slug(label) / (slug(name) + '.joblib')).exists()}
    scores = cross_validate(train, columns, missing, target) if missing else {}

    for name, model in candidates.items():
        path = folder / slug(label) / (slug(name) + '.joblib')
        if path.exists():
            rows.append(load_checkpoint(path)['metrics'])
            print('Resumed:', label, name, flush=True)
            continue

        model.fit(X_train, y_train, sample_weight=weights)

        metrics = scores[name]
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


def bootstrap_interval(y, prob, metric, repeats=1000):
    rng = np.random.default_rng(42)
    y, prob = np.asarray(y), np.asarray(prob)
    draws = []
    for _ in range(repeats):
        rows = rng.integers(0, len(y), len(y))
        draws.append(metric(y[rows], prob[rows]))
    return np.percentile(draws, [2.5, 97.5]).round(4).tolist()


def test_selected(checkpoint, test):
    values = transform(test, checkpoint)
    metrics = evaluate(checkpoint['model'], values, test['churn'])
    prob = checkpoint['model'].predict_proba(values)[:, 1]
    metrics['roc_auc_ci'] = bootstrap_interval(test['churn'], prob, roc_auc_score)
    metrics['pr_auc_ci'] = bootstrap_interval(test['churn'], prob, average_precision_score)
    return metrics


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
            rows.extend(run_experiment(train, sets[source], label, target, folder))

    results = pd.DataFrame(rows)
    results['selected'] = results.index == select(results)
    results.to_json(HERE / 'results_classification.json', orient='records', indent=2)
    print(results.round(4).to_string(index=False))

    best = results[results['selected']].iloc[0]
    path = folder / slug(best['dataset']) / (slug(best['model']) + '.joblib')
    checkpoint = load_checkpoint(path)
    checkpoint['metrics'] = {**checkpoint['metrics'], **test_selected(checkpoint, test)}
    save_best(HERE, folder, path, checkpoint)
    (HERE / 'results_test.json').write_text(json.dumps(checkpoint['metrics'], indent=2, default=float),
                                            encoding='utf-8')
    print('Test set, selected model only:', checkpoint['metrics'])

    visualize(results, HERE / 'classification_metrics.png')
    return results


if __name__ == '__main__':
    main()
