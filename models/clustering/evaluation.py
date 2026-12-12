'''
- Silhouette Score: Mức độ tách biệt giữa các cụm (càng cao càng tốt)
- Davies-Bouldin Index: Mức độ tương đồng giữa các cụm (càng thấp càng tốt)
- MSE: Sai số khoảng cách tới centroid
- Stability: ARI giữa các lần fit trên subsample
'''
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, pairwise_distances_argmin
import pandas as pd


def evaluate(data, centroids, labels):
    return {'silhouette': silhouette_score(data, labels, sample_size=min(1500, len(data)), random_state=42),
            'davies_bouldin': davies_bouldin_score(data, labels),
            'mse': np.mean(np.sum((data - centroids[labels]) ** 2, axis=1)),
            'min_cluster_share': np.bincount(labels, minlength=len(centroids)).min()/len(labels)}


def find_best_k(data, train, min_k=2, max_k=12):
    result = []

    rng = np.random.default_rng(42)
    samples = []

    for _ in range(3):
        samples.append(rng.choice(len(data), int(.8*len(data)), replace=False))

    for k in range(min_k, max_k + 1):
        centroids, labels = train(data, k)
        metrics = evaluate(data, centroids, labels)

        stability = []
        for i, sample in enumerate(samples):
            centers, _ = train(data[sample], k, seed=43+i)
            predicted = pairwise_distances_argmin(data, centers)
            stability.append(adjusted_rand_score(labels, predicted))

        metrics['stability'] = np.mean(stability)
        metrics['k'] = k
        result.append(metrics)

    result = pd.DataFrame(result)

    # Ưu tiên cụm ổn định, đủ lớn; không ép k theo elbow
    candidates = result[(result['min_cluster_share'] >= .05) & (result['stability'] >= .75)]

    if candidates.empty:
        candidates = result[result['min_cluster_share'] >= .05]

    if candidates.empty:
        candidates = result

    best_k = candidates.loc[candidates['silhouette'].idxmax(), 'k']

    return int(best_k), result


def find_elbow(results):
    # Khoảng cách tới đường nối 2 đầu sau khi normalize, chỉ là heuristic
    x = results['k'].to_numpy(dtype=float)
    y = results['mse'].to_numpy(dtype=float)

    if np.ptp(y) == 0 or len(x) < 3:
        return None, 0.0

    x = (x-x[0])/(x[-1]-x[0])
    y = (y-y[-1])/(y[0]-y[-1])

    gap = (1-x-y)/np.sqrt(2)

    idx = int(np.argmax(gap))

    elbow = None

    if gap[idx] >= .10:
        elbow = int(results.iloc[idx]['k'])

    return elbow, float(gap[idx])
