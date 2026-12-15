import matplotlib.pyplot as plt


def visualize(results, path):
    scores = results.pivot(index='dataset', columns='model', values='roc_auc')
    scores.plot.bar(figsize=(10, 5))
    plt.ylabel('ROC-AUC')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
