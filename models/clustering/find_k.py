from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from preprocessing import preprocess
from model import train_emeans, train_kmeans
from evaluation import find_best_k, find_elbow
from visualization import plot_metrics


ROOT = Path(__file__).resolve().parents[1]


def run_search(df, plot=True):
    results = []

    for method in ['baseline', 'standard', 'log_clip', 'robust']:
        processed_data = preprocess(df, method)

        for name, train in [('K-Means', train_kmeans), ('E-Means', train_emeans)]:
            try:
                with threadpool_limits(limits=2):
                    k, metrics = find_best_k(processed_data, train)
            except ImportError as e:
                print(name, 'skipped:', e)
                continue

            elbow, strength = find_elbow(metrics)
            print(method, name, 'optimal k:', k, 'elbow:', elbow, 'strength:', round(strength, 3))

            metrics['method'] = method
            metrics['model'] = name
            metrics['selected'] = metrics['k'] == k
            metrics['elbow'] = elbow
            metrics['elbow_strength'] = strength
            results.append(metrics)

    results = pd.concat(results, ignore_index=True)

    if plot:
        plot_metrics(results)

    return results


if __name__ == '__main__':
    df = pd.read_csv(ROOT / 'data/final_data/customer_master_merged.csv')
    run_search(df)
