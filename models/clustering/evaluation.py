'''
Tạm dùng 3 metrics:
- Silhouette Score: Mức độ tách biệt giữa các cụm (càng cao càng tốt)
- Davies-Bouldin Index: Mức độ tương đồng giữa các cụm (càng thấp càng tốt)
- MSE: Sai số khoảng cách tới centroid
'''

import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
import pandas as pd
from kneed import KneeLocator

def evaluate(data, centroids, labels):
    silhouette = silhouette_score(data, labels)
    db = davies_bouldin_score(data, labels)
    mse = np.mean(np.sum((data - centroids[labels]) ** 2, axis=1))

    #print("Silhouette:", silhouette)
    #print("Davies-Bouldin:", db)
    #print("MSE:", mse)

    return {
        "silhouette": silhouette,
        "davies_bouldin": db,
        "mse": mse
    }

def find_best_k(data, train, min_k=2, max_k=20):
    # Tìm điểm elbow
    result = []

    for k in range(min_k, max_k + 1):
        centroids, labels = train(data, k)

        metrics = evaluate(data, centroids, labels)
        metrics['k'] = k
        result.append(metrics)

    result = pd.DataFrame(result)

    best_k = result.loc[result['silhouette'].idxmax(), 'k']

    return int(best_k), result

def find_elbow(results):

    knee = KneeLocator(
        results["k"],
        results["mse"],
        curve="convex",
        direction="decreasing"
    )

    return knee.elbow