"""Load the saved models and score customers.

Preprocessing is done by models/inference.py, the code the model team used to
evaluate the checkpoints, so the deployed scores match the reported results.
"""
import importlib.util
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import pairwise_distances_argmin

from . import config
from .features import CATEGORICAL_FIELDS, INPUT_FIELDS, derive_features


def _load_inference():
    spec = importlib.util.spec_from_file_location('model_inference', config.INFERENCE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def risk_tier(score):
    if score >= config.HIGH_RISK_SCORE:
        return 'High'
    if score >= config.MEDIUM_RISK_SCORE:
        return 'Medium'
    return 'Low'


def _source_feature(encoded_name, features):
    """Map an encoded column (one-hot, missing indicator) back to its input feature."""
    if encoded_name in features:
        return encoded_name
    if encoded_name.startswith('missingindicator_'):
        return encoded_name[len('missingindicator_'):]
    for column in CATEGORICAL_FIELDS:
        if encoded_name.startswith(column + '_'):
            return column
    return encoded_name


class Scorer:
    def __init__(self):
        self.inference = _load_inference()
        self.classifier = joblib.load(config.CLASSIFIER_PATH)
        self.clustering = joblib.load(config.CLUSTERING_PATH)
        self.class_features = list(self.classifier['features'])
        self.cluster_features = list(self.clustering['features'])
        self.encoded_names = list(self.classifier['encoded_feature_names'])
        self.encoded_sources = [_source_feature(n, self.class_features) for n in self.encoded_names]

        self.customers = pd.read_csv(config.FEATURES_PATH).set_index('customer_id', drop=False)
        base = self.score(self.customers, with_percentile=False)
        self.reference_scores = np.sort(base['churn_score'].to_numpy())
        self.customers['churn_score'] = base['churn_score'].to_numpy()
        self.customers['segment_id'] = base['segment_id'].to_numpy()
        self.segments = self._segment_profiles()
        self.intelligence = self._load_intelligence()

    # ------------------------------------------------------------- scoring
    def churn_scores(self, features):
        values = self.inference.transform(features, self.classifier)
        return self.classifier['model'].predict_proba(values)[:, 1].astype(np.float64)

    def segment_ids(self, features):
        values = self.inference.transform(features, self.clustering)
        return pairwise_distances_argmin(values, self.clustering['centroids'])

    def percentile(self, scores):
        """Share of the customer base with a lower or equal score."""
        ranks = np.searchsorted(self.reference_scores, scores, side='right')
        return ranks / len(self.reference_scores)

    def score(self, raw, with_percentile=True):
        """Score a table of raw customer fields. Returns one row per customer."""
        features = derive_features(raw[INPUT_FIELDS])
        scores = self.churn_scores(features)
        result = pd.DataFrame({
            'churn_score': scores,
            'churn_prediction': (scores >= config.HIGH_RISK_SCORE).astype(int),
            'risk_tier': [risk_tier(s) for s in scores],
            'segment_id': self.segment_ids(features),
        }, index=raw.index)
        if with_percentile:
            result['risk_percentile'] = self.percentile(scores)
            result['segment_name'] = result['segment_id'].map(
                lambda s: self.segments.loc[s, 'segment_name'])
        return result

    def explain(self, raw, top=5):
        """Largest contributions to the churn score (SHAP values in log-odds)."""
        features = derive_features(raw[INPUT_FIELDS])
        values = self.inference.transform(features, self.classifier)
        booster = self.classifier['model'].get_booster()
        contributions = booster.predict(xgb.DMatrix(values), pred_contribs=True)[:, :-1]
        out = []
        for i in range(len(raw)):
            totals = pd.Series(contributions[i], index=self.encoded_sources).groupby(level=0).sum()
            totals = totals.reindex(totals.abs().sort_values(ascending=False).index)[:top]
            row = features.iloc[i]
            out.append([{
                'feature': name,
                'value': None if pd.isna(row[name]) else (row[name].item() if hasattr(row[name], 'item') else row[name]),
                'impact': round(float(impact), 4),
                'direction': 'raises risk' if impact > 0 else 'lowers risk',
            } for name, impact in totals.items()])
        return out

    # ------------------------------------------------------------ segments
    def _segment_profiles(self):
        data = derive_features(self.customers[INPUT_FIELDS]).assign(
            segment_id=self.customers['segment_id'].to_numpy(),
            churn=self.customers['churn'].to_numpy(),
            churn_score=self.customers['churn_score'].to_numpy())
        columns = ['avg_monthly_tx_2025', 'avg_monthly_logins_2025', 'avg_monthly_amount_2025',
                   'recency_days', 'balance', 'age', 'active_member', 'avg_monthly_complaints']
        profiles = data.groupby('segment_id')[columns].mean()
        profiles.insert(0, 'customers', data.groupby('segment_id').size())
        profiles.insert(1, 'share', profiles['customers'] / len(data))
        profiles['churn_rate'] = data.groupby('segment_id')['churn'].mean()
        profiles['avg_churn_score'] = data.groupby('segment_id')['churn_score'].mean()
        # Provisional names until the Customer Intelligence personas are merged
        order = profiles['avg_monthly_tx_2025'].rank(method='first')
        names = {1: 'Low-activity customers', len(profiles): 'Active mainstream customers'}
        profiles['segment_name'] = [names.get(int(r), f'Segment {s}') for s, r in order.items()]
        return profiles

    def _load_intelligence(self):
        """Customer Intelligence output (CLV, priority, actions) if it is available."""
        path = config.INTELLIGENCE_PATH
        if not path.is_file():
            return None
        table = pd.read_csv(path)
        table['customer_id'] = pd.to_numeric(table['customer_id'], errors='coerce')
        table = table.dropna(subset=['customer_id']).astype({'customer_id': 'int64'})
        if 'persona' in table and 'segment_id' in table:
            names = table.groupby('segment_id')['persona'].first()
            self.segments['segment_name'] = self.segments.index.map(names).fillna(
                self.segments['segment_name'])
        return table.set_index('customer_id')

    def intelligence_for(self, customer_id):
        if self.intelligence is None or customer_id not in self.intelligence.index:
            return None
        keep = ['clv', 'clv_potential', 'value_tier', 'priority', 'recommended_action',
                'recommended_offer', 'recommended_channel', 'expected_net_benefit']
        row = self.intelligence.loc[customer_id]
        return {k: (None if pd.isna(row[k]) else row[k]) for k in keep if k in row.index}


@lru_cache(maxsize=1)
def get_scorer():
    return Scorer()
