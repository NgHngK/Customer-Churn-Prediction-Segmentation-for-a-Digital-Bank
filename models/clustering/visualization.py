import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def visualize(data, labels, path):
    pca = PCA(n_components=3)
    points = pca.fit_transform(data)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=labels, cmap='tab10', s=10, alpha=.5)

    ax.set(xlabel='PC1', ylabel='PC2', zlabel='PC3', title='Customer segmentation')

    fig.savefig(path, dpi=150)
    plt.close(fig)
    return pca.explained_variance_ratio_.tolist()


def plot_metrics(results, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric in zip(axes.flat, ['silhouette', 'davies_bouldin', 'mse', 'stability']):
        for (dataset, method, model), group in results.groupby(['dataset', 'method', 'model']):
            ax.plot(group['k'], group[metric], label=f'{dataset}: {method}: {model}')

        ax.set(title=metric, xlabel='Number of clusters')

    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()

    fig.savefig(path, dpi=150)
    plt.close(fig)
