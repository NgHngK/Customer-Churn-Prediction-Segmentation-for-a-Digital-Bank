from sklearn.cluster import KMeans


def train_emeans(data, k, seed=42):
    from faiss.contrib.e_means import NumpyEmeans

    model = NumpyEmeans(data.shape[1], k, nepochs=5, seed=seed)
    centroids, _ = model.train(data)
    distances, labels = model.assign(data)

    return centroids, labels.ravel()


def train_kmeans(data, k, seed=42):
    model = KMeans(n_clusters=k, random_state=seed, n_init=10, max_iter=300)
    model.fit(data)

    return model.cluster_centers_, model.labels_
