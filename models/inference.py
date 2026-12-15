from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances_argmin


def transform(data, checkpoint):
    missing = [c for c in checkpoint['features'] if c not in data.columns]
    if missing:
        raise ValueError('Missing features: ' + ', '.join(missing))

    state = checkpoint['preprocessing']
    parts = []
    if state['numeric']:
        numeric = data[state['numeric']].copy()
        for column in state['log_features']:
            numeric[column] = np.log1p(numeric[column].clip(lower=0))
        for column, bounds in state.get('clip_bounds', {}).items():
            numeric[column] = numeric[column].clip(*bounds)
        values = state['imputer'].transform(numeric)
        parts.append(state['scaler'].transform(values))

    if state.get('categorical'):
        parts.append(state['encoder'].transform(data[state['categorical']]))

    values = np.column_stack(parts)
    if checkpoint['task'] == 'clustering':
        values = values.astype(np.float32)
    if checkpoint['pca'] is not None:
        values = checkpoint['pca'].transform(values)
    return values


def predict(data, checkpoint_path):
    checkpoint = joblib.load(checkpoint_path)
    values = transform(data, checkpoint)
    result = pd.DataFrame(index=data.index)
    if 'customer_id' in data:
        result['customer_id'] = data['customer_id']

    if checkpoint['task'] == 'classification':
        model = checkpoint['model']
        result['churn_prediction'] = model.predict(values)
        result['churn_probability'] = model.predict_proba(values)[:, 1]
    else:
        result['cluster'] = pairwise_distances_argmin(values, checkpoint['centroids'])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default='predictions.csv')
    args = parser.parse_args()
    result = predict(pd.read_csv(args.input), args.checkpoint)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.head().to_string(index=False))


if __name__ == '__main__':
    main()
