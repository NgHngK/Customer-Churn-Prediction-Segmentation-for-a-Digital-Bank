from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from preprocessing import preprocess, base_features, behavior_features
from model import models, train_selected
from evaluation import evaluate
from visualization import visualize


ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "models"))

from results import save_results


def main():
    data_path = ROOT / 'data/final_data/customer_master_merged.csv'
    df = pd.read_csv(data_path)

    y = df['churn'].astype(int)

    train_idx, test_idx = train_test_split(df.index, test_size=.2, random_state=42, stratify=y)
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    print('Train:', len(train_idx), 'Test:', len(test_idx))
    print(y_train.value_counts())

    results = []
    importances = {}

    # Dùng cùng train-test split để so sánh Kaggle và merged
    for dataset, columns in [('Kaggle', base_features), ('Merged', base_features + behavior_features)]:
        X = df[columns].copy()

        if 'recency_days' in X:
            X['recency_days'] = X['recency_days'].fillna(df['active_months_2025'] * 31)

        X_train, X_test, feature_names = preprocess(X.loc[train_idx], X.loc[test_idx])

        for name, model in models().items():
            model.fit(X_train, y_train, sample_weight=sample_weights)

            metrics = {'dataset': dataset, 'model': name}
            metrics.update(evaluate(model, X_test, y_test))
            results.append(metrics)

            if name == 'Random Forest':
                importances[dataset] = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
                selected_model, selector = train_selected(model, X_train, y_train, sample_weights)

                X_test_selected = selector.transform(X_test)
                metrics = {'dataset': dataset, 'model': 'Random Forest selected'}
                metrics.update(evaluate(selected_model, X_test_selected, y_test))
                results.append(metrics)

    results = pd.DataFrame(results)

    save_results('classification', results.to_dict('records'))
    print(results.round(4).to_string(index=False))

    # Chưa chọn model cuối cùng trên test set
    visualize(importances)

    return results


if __name__ == '__main__':
    main()
