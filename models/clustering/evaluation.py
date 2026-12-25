import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, pairwise_distances_argmin, calinski_harabasz_score


def evaluate(data, centroids, labels):
    return {'silhouette': silhouette_score(data, labels, sample_size=min(800, len(data)), random_state=42),
            'davies_bouldin': davies_bouldin_score(data, labels),
            'calinski_harabasz': calinski_harabasz_score(data, labels),
            'mse': np.mean(np.sum((data - centroids[labels]) ** 2, axis=1)),
            'min_cluster_share': np.bincount(labels, minlength=len(centroids)).min() / len(labels)}


def resampled_stability(data, train, k, labels, repeats=20):
    scores = []
    for i in range(repeats):
        rng = np.random.default_rng(100 + i)
        sample = rng.choice(len(data), int(.8 * len(data)), replace=False)
        centers, _ = train(data[sample], k, seed=43 + i)
        scores.append(adjusted_rand_score(labels, pairwise_distances_argmin(data, centers)))
    return float(np.mean(scores)), float(np.min(scores))


def find_best_k(data, train, min_k=2, max_k=12, reference=None, checkpoint_dir=None, checkpoint_base=None):
    from checkpoint_utils import load_checkpoint, save_checkpoint

    result = []
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(2):
        sample = rng.choice(len(data), int(.8 * len(data)), replace=False)
        samples.append(sample)

    for k in range(min_k, max_k + 1):
        path = None
        if checkpoint_dir is not None:
            path = checkpoint_dir / f'k_{k:02d}.joblib'
            if path.exists():
                result.append(load_checkpoint(path)['metrics'])
                print('Resumed:', path, flush=True)
                continue

        centroids, labels = train(data, k)
        metrics = evaluate(data, centroids, labels)

        if reference is not None:
            metrics['reference_silhouette'] = silhouette_score(reference, labels, sample_size=min(800, len(reference)), random_state=42)

        stability = []

        for i, sample in enumerate(samples):
            centers, _ = train(data[sample], k, seed=43 + i)
            predicted = pairwise_distances_argmin(data, centers)
            stability.append(adjusted_rand_score(labels, predicted))

        metrics.update({'stability': np.mean(stability), 'k': k})
        if path is not None:
            checkpoint = dict(checkpoint_base)
            checkpoint.update(centroids=centroids, labels=labels, metrics=metrics)
            save_checkpoint(path, checkpoint)
        result.append(metrics)

    result = pd.DataFrame(result)

    candidates = result[(result['min_cluster_share'] >= .05) & (result['stability'] >= .75)]

    if candidates.empty:
        candidates = result[result['min_cluster_share'] >= .05]
    if candidates.empty:
        candidates = result
    best_index = candidates['silhouette'].idxmax()
    best_k = int(candidates.loc[best_index, 'k'])
    return best_k, result
