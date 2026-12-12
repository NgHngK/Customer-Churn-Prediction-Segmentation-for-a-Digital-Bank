# Dùng PCA để visualize, không dùng PCA để train
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def visualize(data, labels, show=True):
    pca = PCA(n_components=3)
    data_3d = pca.fit_transform(data)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(data_3d[:, 0], data_3d[:, 1], data_3d[:, 2], c=labels, cmap='tab10', s=10, alpha=.5)

    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_zlabel('PC3')
    ax.set_title('Customer segmentation')

    if show:
        plt.show()

    return pca.explained_variance_ratio_


def plot_metrics(results, show=True):
    metrics = ['silhouette', 'davies_bouldin', 'mse', 'stability']
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, metric in zip(axes.flat, metrics):
        for (method, model), group in results.groupby(['method', 'model']):
            ax.plot(group['k'], group[metric], marker='o', label=f'{method}: {model}')

        ax.set_title(metric)

        ax.set_xlabel('Number of clusters')
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)

    plt.tight_layout()

    if show:
        plt.show()
