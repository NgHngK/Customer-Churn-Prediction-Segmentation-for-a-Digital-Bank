from faiss.contrib.e_means import NumpyEmeans
from sklearn.cluster import KMeans 

def train_emeans(data, k):
    shape = data.shape[1]

    model = NumpyEmeans(
        shape,
        k,
        nepochs=5,
        seed=42,
    )

    centroids, _ = model.train(data)

    distances, labels = model.assign(data)
    return centroids, labels.ravel()

def train_kmeans(data, k):
    model = KMeans(n_clusters=k, random_state=42, n_init=1, max_iter=300)

    model.fit(data)

    centroids = model.cluster_centers_
    labels = model.labels_

    return centroids, labels 