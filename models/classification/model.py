import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

TUNING_FILE = Path(__file__).resolve().parent / 'tuning.json'


def build(name, params):
    if name == 'Logistic Regression':
        return LogisticRegression(max_iter=1000, random_state=42, **params)
    if name == 'Random Forest':
        return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2, **params)
    return XGBClassifier(random_state=42, n_jobs=2, eval_metric='logloss', **params)


def models():
    best = json.loads(TUNING_FILE.read_text(encoding='utf-8'))['best']
    return {name: build(name, params) for name, params in best.items()}
