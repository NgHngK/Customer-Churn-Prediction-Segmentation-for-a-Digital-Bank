import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import numpy as np

from preprocessing import preprocess
from model import train_emeans, train_kmeans
from evaluation import find_best_k
from checkpoint_utils import slug

EXPERIMENTS = [
    ('Kaggle', 'Kaggle', 'log_clip', None),
    ('Behavior', 'Behavior', 'log_clip', None),
    ('Behavior compact', 'Behavior compact', 'log_clip', None),
    ('Merged', 'Merged', 'log_clip', None),
    ('Selected', 'Selected', 'log_clip', None),
    ('Selected', 'Selected', 'standard', None),
    ('Selected', 'Selected', 'robust', None),
    ('Selected PCA 90%', 'Selected', 'log_clip', .90),
    ('Full numeric', 'Full numeric', 'log_clip', None),
    ('Full numeric PCA 90%', 'Full numeric', 'log_clip', .90),
    ('Full numeric PCA 95%', 'Full numeric', 'log_clip', .95),
    ('Full filtered', 'Full filtered', 'log_clip', None),
]


def prepare_data(df, columns, method, target=None, return_state=False):
    data, state = preprocess(df, columns, method, return_state=True)
    if target is None:
        if return_state:
            return data, 1.0, state, None
        return data, 1.0

    pca = PCA(n_components=target, svd_solver='full')
    data = pca.fit_transform(data)
    variance = pca.explained_variance_ratio_.sum()
    if return_state:
        return data, variance, state, pca
    return data, variance


def run_experiment(df, columns, method, target, reference, train, folder, label, source, name):
    data, variance, state, pca = prepare_data(df, columns, method, target, return_state=True)
    base = {"task": "clustering", "features": columns, "preprocessing": state, "pca": pca,
            "dataset": label, "source_set": source, "method": method, "model": name,
            "pca_target": target, "variance_retained": variance,
            "input_dimensions": data.shape[1]}

    k, metrics = find_best_k(data, train, reference=reference, checkpoint_dir=folder, checkpoint_base=base)

    metrics['features'] = len(columns)
    metrics['input_dimensions'] = data.shape[1]
    metrics['pca_target'] = np.nan if target is None else target
    metrics['variance_retained'] = variance
    metrics['selected'] = metrics['k'] == k
    return k, metrics


def run_search(df, sets, folder):
    results = []
    skipped = []
    reference = preprocess(df, sets['Full numeric'], 'log_clip')
    algorithms = [('K-Means', train_kmeans), ('E-Means', train_emeans)]

    with threadpool_limits(limits=2):
        for label, source, method, target in EXPERIMENTS:
            for name, train in algorithms:
                if name in skipped:
                    continue
                try:
                    path = folder / slug(name) / slug(label + "_" + method)
                    k, metrics = run_experiment(df, sets[source], method, target, reference, train, path, label, source, name)
                except ImportError as e:
                    print(name, 'skipped:', e)
                    skipped.append(name)
                    continue

                metrics['dataset'] = label
                metrics['source_set'] = source
                metrics['method'] = method
                metrics['model'] = name
                results.append(metrics)
                print(label, method, name, 'optimal k:', k, flush=True)

    return pd.concat(results, ignore_index=True), skipped
