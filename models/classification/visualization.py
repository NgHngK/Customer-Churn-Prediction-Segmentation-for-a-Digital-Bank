import matplotlib.pyplot as plt


def visualize(results, path):
    scores = results.pivot(index='dataset', columns='model', values='cv_roc_auc')
    scores.plot.bar(figsize=(10, 5))
    plt.ylabel('Cross-validated ROC-AUC')
    plt.ylim(.7, .9)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
