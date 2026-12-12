import matplotlib.pyplot as plt


def visualize(importances):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, (dataset, importance) in zip(axes, importances.items()):
        importance.head(15).sort_values().plot(kind='barh', ax=ax)
        ax.set_title(dataset)

    plt.tight_layout()
    plt.show()
