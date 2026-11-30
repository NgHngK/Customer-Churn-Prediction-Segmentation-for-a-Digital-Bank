# Do dữ liệu có 7 chiều nên dùng tạm PCA để visualize

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def visualize(data, labels):
    pca = PCA(n_components=3)
    data_3d = pca.fit_transform(data)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(
        data_3d[:, 0],
        data_3d[:, 1],
        data_3d[:, 2],
        c=labels,
        cmap='tab10',
        s=10,
        alpha=0.6,
    )

    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_ylabel('PC3')
    ax.set_title('Customer segmentation')

    plt.show()

def plot_metrics(em_results, km_results):
    metrics = ["silhouette", "davies_bouldin", "mse"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, metric in zip(axes, metrics):
        ax.plot(
            em_results["k"],
            em_results[metric],
            marker="o",
            label="E-Means"
        )

        ax.plot(
            km_results["k"],
            km_results[metric],
            marker="o",
            label="K-Means"
        )

        ax.set_title(metric)
        ax.set_xlabel("Number of clusters")
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()