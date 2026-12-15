from pathlib import Path
import json
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

from segments import profile_clusters
from visualization import visualize, plot_metrics

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))
from checkpoint_utils import run_directory, load_checkpoint, save_best, slug
from inference import transform
from find_k import run_search


def select_model(results):
    candidates = results[results['selected'] & (results['dataset'] != 'Kaggle')]
    stable = candidates[(candidates['stability'] >= .75) & (candidates['min_cluster_share'] >= .05)]

    if not stable.empty:
        candidates = stable
    return candidates.sort_values(['reference_silhouette', 'stability'], ascending=False).iloc[0]


def main():
    dataset = ROOT / 'data/final/final_features.csv'
    folder = run_directory(HERE, dataset)
    df = pd.read_csv(dataset)
    sets = json.loads((HERE / 'selected_features.json').read_text())

    results, skipped = run_search(df, sets, folder)

    best = select_model(results)
    columns = sets[best['source_set']]
    path = folder / slug(best['model']) / slug(best['dataset'] + '_' + best['method']) / f"k_{int(best['k']):02d}.joblib"
    checkpoint = load_checkpoint(path)
    with threadpool_limits(limits=2):
        data = transform(df, checkpoint)
    labels = checkpoint['labels']
    save_best(HERE, folder, path, checkpoint)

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
