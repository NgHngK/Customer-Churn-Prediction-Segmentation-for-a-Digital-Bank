from pathlib import Path
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from model import train_emeans, train_kmeans
from find_k import run_search, prepare_data
from segments import profile_clusters
from visualization import visualize, plot_metrics

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def select_model(results):
    candidates = results[results['selected'] & (results['dataset'] != 'Kaggle')]
    stable = candidates[(candidates['stability'] >= .75) & (candidates['min_cluster_share'] >= .05)]

    if not stable.empty:
        candidates = stable
    return candidates.sort_values(['reference_silhouette', 'stability'], ascending=False).iloc[0]


def main():
    df = pd.read_csv(ROOT / 'data/final/final_features.csv')
    sets = json.loads((HERE / 'selected_features.json').read_text())

    results, skipped = run_search(df, sets)

    best = select_model(results)
    columns = sets[best['source_set']]
    target = None
    if pd.notna(best['pca_target']):
        target = float(best['pca_target'])

    if best['model'] == 'K-Means':
        train = train_kmeans
    else:
        train = train_emeans

    with threadpool_limits(limits=2):
        data, _ = prepare_data(df, columns, best['method'], target)
        centroids, labels = train(data, int(best['k']))

    profiles = profile_clusters(df, labels, columns)
    variance = visualize(data, labels, HERE / 'clusters.png')
    plot_metrics(results, HERE / 'clustering_metrics.png')

    summary = {
        'selected_model': best.to_dict(),
        'features': columns,
        'search': results.to_dict('records'),
        'ablation_best_k': results[results['selected']].to_dict('records'),
        'ablation_fixed_k': results[results['k'].isin([2, 3, 5])].to_dict('records'),
        'cluster_profiles': profiles.reset_index().to_dict('records'),
        'skipped_models': skipped,
        'pca_variance': variance
    }

    path = HERE / 'results_clustering.json'
    path.write_text(pd.Series(summary).to_json(indent=2), encoding='utf-8')
    print(profiles.round(3).to_string())
    return summary


if __name__ == '__main__':
    main()
