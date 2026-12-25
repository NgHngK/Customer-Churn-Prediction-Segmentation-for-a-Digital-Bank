from pathlib import Path
import json
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

from evaluation import resampled_stability
from model import train_kmeans
from segments import profile_clusters
from visualization import visualize, plot_metrics

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))
from checkpoint_utils import run_directory, load_checkpoint, save_best, slug
from inference import transform
from find_k import run_search


FINAL_SET = 'Behavior compact'
MIN_STABILITY = .95
MIN_SHARE = .05


def select_model(results, df, folder):
    rows = results[(results['dataset'] == FINAL_SET) & (results['model'] == 'K-Means') & (results['k'] <= 8)].copy()
    for index, row in rows.iterrows():
        checkpoint = load_checkpoint(checkpoint_path(folder, row))
        data = transform(df, checkpoint)
        mean, low = resampled_stability(data, train_kmeans, int(row['k']), checkpoint['labels'])
        rows.loc[index, ['stability', 'stability_min']] = mean, low

    stable = rows[(rows['stability'] >= MIN_STABILITY) & (rows['min_cluster_share'] >= MIN_SHARE)]
    best = stable.sort_values('k').iloc[-1]
    return best, rows


def checkpoint_path(folder, row):
    return folder / slug(row['model']) / slug(row['dataset'] + '_' + row['method']) / f"k_{int(row['k']):02d}.joblib"


def main():
    dataset = ROOT / 'data/final/final_features.csv'
    folder = run_directory(HERE, dataset)
    df = pd.read_csv(dataset)
    sets = json.loads((HERE / 'selected_features.json').read_text())

    results, skipped = run_search(df, sets, folder)

    with threadpool_limits(limits=2):
        best, confirmation = select_model(results, df, folder)
    columns = sets[best['source_set']]
    path = checkpoint_path(folder, best)
    checkpoint = load_checkpoint(path)
    checkpoint['metrics'].update(stability=best['stability'], stability_min=best['stability_min'])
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
        'confirmation': confirmation.to_dict('records'),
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
