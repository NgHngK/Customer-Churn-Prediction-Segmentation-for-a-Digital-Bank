"""Data drift, prediction drift and performance checks with retraining triggers.

Reference data: the training customers, scored by the deployed model.
Current data: a batch of customers (simulated month or logged API requests).
Evidently computes PSI per feature and builds the HTML report. The triggers in
thresholds.json turn the numbers into OK / WARNING / RETRAIN.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from core import config
from core.features import CATEGORICAL_FIELDS, derive_features
from core.scoring import get_scorer

STATUS_ORDER = {'OK': 0, 'WARNING': 1, 'RETRAIN': 2}


def monitored_features(scorer):
    """Inputs of both deployed models, in a stable order."""
    return list(dict.fromkeys(scorer.class_features + scorer.cluster_features))


def key_features(scorer, count):
    """Most important classifier inputs (XGBoost gain, one-hot columns summed)."""
    importance = pd.Series(scorer.classifier['model'].feature_importances_, index=scorer.encoded_sources)
    return importance.groupby(level=0).sum().sort_values(ascending=False).index[:count].tolist()


def prepare(raw, scorer):
    """Model features plus score and predicted label for one batch."""
    features = derive_features(raw)
    scores = scorer.churn_scores(features)
    columns = monitored_features(scorer)
    out = features[columns].copy()
    out['churn_score'] = scores
    out['churn_prediction'] = (scores >= config.MODEL_THRESHOLD).astype(int)
    if 'churn' in raw:
        out['churn'] = raw['churn'].astype(int).to_numpy()
    return out


@lru_cache(maxsize=1)
def reference_data():
    scorer = get_scorer()
    train = scorer.customers[scorer.customers['split'] == 'train']
    return prepare(train, scorer)


def _definition(columns, with_labels):
    numerical = [c for c in columns if c not in CATEGORICAL_FIELDS + ['churn', 'churn_prediction']]
    categorical = [c for c in columns if c in CATEGORICAL_FIELDS]
    classification = None
    if with_labels:
        classification = [BinaryClassification(target='churn', prediction_labels='churn_prediction',
                                               prediction_probas='churn_score')]
    return DataDefinition(numerical_columns=numerical, categorical_columns=categorical,
                          classification=classification)


def _performance(current):
    y, score, pred = current['churn'], current['churn_score'], current['churn_prediction']
    return {
        'roc_auc': float(roc_auc_score(y, score)),
        'pr_auc': float(average_precision_score(y, score)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'f1': float(f1_score(y, pred, zero_division=0)),
    }


def evaluate_batch(current_raw, report_path=None):
    """Run every check on one batch. Returns a JSON-ready dict."""
    scorer = get_scorer()
    thresholds = config.load_thresholds()
    reference = reference_data()
    current = prepare(current_raw, scorer)
    with_labels = 'churn' in current and current['churn'].nunique() == 2
    feature_names = monitored_features(scorer)
    # PSI is unstable on mostly empty columns, so those are checked by missing rate only
    filled = reference[feature_names].notna().mean()
    drift_features = [c for c in feature_names if filled[c] >= thresholds['min_filled_share_for_psi']]
    sparse_features = [c for c in feature_names if c not in drift_features]
    columns = feature_names + ['churn_score']
    drift_columns = drift_features + ['churn_score']
    keep = columns + (['churn', 'churn_prediction'] if with_labels else [])

    # PSI needs large samples. Smaller batches (for example a few live requests) use
    # Evidently's statistical tests instead: KS for numbers, chi-square for categories.
    use_psi = len(current) >= thresholds['psi_min_rows']
    if use_psi:
        methods = dict(method=thresholds['drift_method'])
        cutoff = thresholds['feature_psi_threshold']
        is_drift = lambda v: v >= cutoff  # noqa: E731
        drift_rule = f'PSI >= {cutoff}'
    else:
        # Set explicitly: Evidently would pick distances because the reference is large
        methods = dict(num_method='ks', cat_method='chisquare')
        cutoff = thresholds['small_sample_p_value']
        is_drift = lambda v: v < cutoff  # noqa: E731
        drift_rule = f'test p-value < {cutoff}'

    definition = _definition(keep, with_labels)
    presets = [DataDriftPreset(columns=drift_columns, threshold=cutoff, **methods)]
    if with_labels:
        presets.append(ClassificationPreset())
    snapshot = Report(presets).run(Dataset.from_pandas(current[keep], data_definition=definition),
                                   Dataset.from_pandas(reference[keep], data_definition=definition))
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(report_path))

    values = {}
    for metric in snapshot.dict()['metrics']:
        config_ = metric.get('config', {})
        if config_.get('type', '').endswith('ValueDrift'):
            values[config_['column']] = float(metric['value'])
    score_value = values.pop('churn_score', float('nan'))
    order = (lambda c: -values[c]) if use_psi else (lambda c: values[c])
    drifted = sorted([c for c in drift_features if c in values and is_drift(values[c])], key=order)
    drift_share = len(drifted) / len(drift_features)
    important = key_features(scorer, thresholds['key_features_count'])
    if use_psi:
        key_drifted = [c for c in drifted if c in important]
    else:
        # Many features are tested at once: a single key feature needs a Bonferroni-adjusted p-value
        strict = cutoff / len(drift_features)
        key_drifted = [c for c in drifted if c in important and values[c] < strict]

    missing_ref = reference[feature_names].isna().mean()
    missing_cur = current[feature_names].isna().mean()
    missing_jump = (missing_cur - missing_ref)
    # The rise must also be larger than sampling noise (3 standard errors)
    noise = 3 * np.sqrt(missing_ref * (1 - missing_ref) / len(current))
    alert = (missing_jump >= thresholds['missing_rate_increase_warning']) & (missing_jump > noise)
    missing_alerts = missing_jump[alert].round(3).to_dict()

    result = {
        'rows': int(len(current)),
        'drift_share': round(drift_share, 4),
        'drift_method': 'psi' if use_psi else 'statistical test',
        'drift_rule': drift_rule,
        'drifted_features': [{'feature': c, ('psi' if use_psi else 'p_value'): round(values[c], 4)}
                             for c in drifted],
        'key_features_drifted': key_drifted,
        'features_checked_for_drift': len(drift_features),
        'sparse_features': sparse_features,
        'score_psi': round(score_value, 4) if use_psi else None,
        'score_drift_p_value': None if use_psi else round(score_value, 4),
        'mean_churn_score': round(float(current['churn_score'].mean()), 4),
        'predicted_churn_rate': round(float(current['churn_prediction'].mean()), 4),
        'reference_predicted_churn_rate': round(float(reference['churn_prediction'].mean()), 4),
        'missing_rate_alerts': missing_alerts,
        ('feature_psi' if use_psi else 'feature_p_values'): {
            k: round(values[k], 4) for k in sorted(values, key=order)},
    }
    if with_labels:
        result['actual_churn_rate'] = round(float(current['churn'].mean()), 4)
        result['performance'] = {k: round(v, 4) for k, v in _performance(current).items()}
    result['status'], result['reasons'] = decide(result, thresholds, scorer)
    return result


def baseline_metrics(scorer=None):
    """Test-set metrics saved with the deployed classifier."""
    metrics = (scorer or get_scorer()).classifier['metrics']
    return {k: float(metrics[k]) for k in ['roc_auc', 'pr_auc', 'precision', 'recall', 'f1']}


def decide(result, t, scorer):
    """Apply the retraining triggers. Returns (status, list of reasons)."""
    reasons = []

    def flag(level, text):
        reasons.append({'level': level, 'reason': text})

    share = result['drift_share']
    if share >= t['drift_share_retrain']:
        flag('RETRAIN', f"{share:.0%} of model features drifted ({result['drift_rule']}), "
                        f"limit {t['drift_share_retrain']:.0%}")
    elif share >= t['drift_share_warning']:
        flag('WARNING', f"{share:.0%} of model features drifted, warning level {t['drift_share_warning']:.0%}")
    if result['key_features_drifted']:
        flag('WARNING', 'Drift in key model features: ' + ', '.join(result['key_features_drifted']))

    score_psi = result['score_psi']
    if score_psi is None:
        p_value = result['score_drift_p_value']
        if p_value < t['small_sample_p_value']:
            flag('WARNING', f"Churn score distribution shifted (test p-value {p_value:.3f})")
    elif score_psi >= t['score_psi_retrain']:
        flag('RETRAIN', f"Churn score distribution shifted (PSI {score_psi:.2f} >= {t['score_psi_retrain']})")
    elif score_psi >= t['score_psi_warning']:
        flag('WARNING', f"Churn score distribution shifted (PSI {score_psi:.2f} >= {t['score_psi_warning']})")

    for feature, jump in result['missing_rate_alerts'].items():
        flag('WARNING', f"Missing values in {feature} rose by {jump:.0%}")

    perf = result.get('performance')
    if perf:
        base = baseline_metrics(scorer)
        drop = base['roc_auc'] - perf['roc_auc']
        if drop >= t['roc_auc_drop_retrain']:
            flag('RETRAIN', f"ROC-AUC fell {drop:.3f} below the baseline {base['roc_auc']:.3f}")
        elif drop >= t['roc_auc_drop_warning']:
            flag('WARNING', f"ROC-AUC fell {drop:.3f} below the baseline {base['roc_auc']:.3f}")
        if base['pr_auc'] - perf['pr_auc'] >= t['pr_auc_drop_retrain']:
            flag('RETRAIN', f"PR-AUC fell to {perf['pr_auc']:.3f} (baseline {base['pr_auc']:.3f})")
        if perf['recall'] < t['recall_min']:
            flag('RETRAIN', f"Recall {perf['recall']:.3f} is below the minimum {t['recall_min']}")

    status = max([r['level'] for r in reasons], key=STATUS_ORDER.get, default='OK')
    return status, reasons
