from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import adjusted_rand_score

from preprocessing import preprocess
from model import train_emeans, train_kmeans
from evaluation import evaluate
from visualization import visualize, plot_metrics
from find_k import run_search
from segments import profile_clusters


ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "models"))

from results import save_results


def main():
    df = pd.read_csv(ROOT / 'data/final_data/customer_master_merged.csv')

    results = run_search(df, plot=False)

    # Chọn trên behavior features; baseline chỉ dùng để so sánh
    candidates = results[results['selected'] & (results['method'] == 'log_clip')].copy()
    stable = candidates[(candidates['stability'] >= .75) & (candidates['min_cluster_share'] >= .05)]

    if not stable.empty:
        candidates = stable

    # Log + clip + standard scaling tránh RobustScaler làm complaint chi phối khoảng cách
    # Silhouette không chứng minh cụm tự nhiên
    best = candidates.sort_values(['silhouette', 'stability'], ascending=False).iloc[0]
    method, k = best['method'], int(best['k'])

    if best['model'] == 'K-Means':
        train = train_kmeans
    else:
        train = train_emeans

    processed_data = preprocess(df, method)

    with threadpool_limits(limits=2):
        centroids, labels = train(processed_data, k)

    print(method, best['model'], 'k =', k)
    print(evaluate(processed_data, centroids, labels))

    profiles = profile_clusters(df, labels)

    summary = {'selected_model': best.to_dict(),
               'best_by_method': results[results['selected']].to_dict('records'),
               'cluster_profiles': profiles.reset_index().to_dict('records')}

    print(profiles.round(3).to_string())

    # Kiểm tra segmentation có bị complaint chi phối không
    if method == 'log_clip':
        with threadpool_limits(limits=2):
            _, labels_without = train(processed_data[:, :-1], k)
        ari = adjusted_rand_score(labels, labels_without)
        print('ARI without complaints:', ari)
        summary['ari_without_complaints'] = ari

    summary['emeans_tested'] = bool((results['model'] == 'E-Means').any())

    save_results('clustering', summary)

    plot_metrics(results, show=False)
    variance = visualize(processed_data, labels, show=False)
    print('PCA variance:', variance)
    plt.show()

    return summary


if __name__ == '__main__':
    main()
