"""Paths and settings for deployment.

Every path can be overridden with an environment variable, so the same code runs
from the repository and inside the Docker image.
"""
import json
import os
from pathlib import Path

DEPLOYMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.getenv('PROJECT_ROOT', DEPLOYMENT_DIR.parent))

MODELS_DIR = PROJECT_ROOT / 'models'
CLASSIFIER_PATH = Path(os.getenv('CLASSIFIER_PATH', MODELS_DIR / 'classification' / 'best_model.joblib'))
CLUSTERING_PATH = Path(os.getenv('CLUSTERING_PATH', MODELS_DIR / 'clustering' / 'best_model.joblib'))
INFERENCE_PATH = MODELS_DIR / 'inference.py'

# Customer feature table built by the data and modeling modules (10,000 customers)
FEATURES_PATH = Path(os.getenv('FEATURES_PATH', PROJECT_ROOT / 'data' / 'final' / 'final_features.csv'))

# Files written at run time. Not committed.
RUNTIME_DIR = Path(os.getenv('RUNTIME_DIR', DEPLOYMENT_DIR / 'runtime'))
DB_PATH = Path(os.getenv('DB_PATH', RUNTIME_DIR / 'predictions.db'))

MONITORING_DIR = DEPLOYMENT_DIR / 'monitoring'
THRESHOLDS_PATH = MONITORING_DIR / 'thresholds.json'
REPORTS_DIR = Path(os.getenv('REPORTS_DIR', MONITORING_DIR / 'reports'))

MODEL_VERSION = os.getenv('MODEL_VERSION', 'xgboost-filtered-38-tuned_kmeans-k4')

# Decision threshold on the raw churn score used in the model evaluation. The
# classifier was trained with balanced class weights, so the raw score is higher than
# the real churn rate. Risk tiers for staff are set on the corrected churn probability
# by the Customer Intelligence module (see core/intelligence.py).
MODEL_THRESHOLD = 0.50


def load_thresholds():
    return json.loads(THRESHOLDS_PATH.read_text(encoding='utf-8'))
