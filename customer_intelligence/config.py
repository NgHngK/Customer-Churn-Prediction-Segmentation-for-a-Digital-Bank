from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
CLUSTERING_RESULTS_FILE: Path = MODELS_DIR / "clustering" / "results_clustering.json"
CLASSIFICATION_RESULTS_FILE: Path = MODELS_DIR / "classification" / "results_classification.json"
CLASSIFICATION_TEST_FILE: Path = MODELS_DIR / "classification" / "results_test.json"
CLASSIFICATION_FEATURES_FILE: Path = MODELS_DIR / "classification" / "selected_features.json"
OUTPUT_ROOT: Path = PACKAGE_DIR / "outputs"
REPORTS_DIR: Path = PACKAGE_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
LATEX_FIGURES_DIR: Path = REPORTS_DIR / "latex" / "figures"

SOURCES = {
    "merged": dict(
        input=PROJECT_ROOT / "data" / "final" / "final_features.csv",
        dataset=DATA_PATH / "customer_intelligence_merged.csv",
        output_dir=OUTPUT_ROOT / "merged",
        periods_per_year=1,
    ),
    "synthetic": dict(
        input=PROJECT_ROOT / "data" / "raw_synthetic" / "customer_master_clean.csv",
        dataset=DATA_PATH / "customer_intelligence_synthetic.csv",
        output_dir=OUTPUT_ROOT / "synthetic",
        periods_per_year=4,
    ),
}
DEFAULT_SOURCE = "merged"

NET_INTEREST_MARGIN = 0.015
TX_FEE_RATE = 0.0025
REVENUE_PER_EXTRA_PRODUCT = 40.0
CREDIT_CARD_REVENUE = 30.0
SERVICE_COST = 25.0
COMPLAINT_COST = 15.0

CLV_HORIZON_YEARS = 5
DISCOUNT_RATE = 0.10
BASELINE_ANNUAL_RETENTION = 0.85

DORMANT_SHARE = 0.5
PERSONA_TOLERANCE = 0.10
DECLINE_SLOPE = -0.03

HIGH_RISK_THRESHOLD = 0.35
MEDIUM_RISK_THRESHOLD = 0.15
HIGH_VALUE_QUANTILE = 0.75
LOW_VALUE_QUANTILE = 0.25

RETENTION_ACTIONS = {
    "P1 - Save now":        dict(contact=40.0, share=0.10, lo=20.0, hi=200.0, save_rate=0.30),
    "P2 - Save efficiently": dict(contact=8.0,  share=0.05, lo=10.0, hi=60.0,  save_rate=0.20),
    "P3 - Nurture":         dict(contact=3.0,  share=0.00, lo=0.0,  hi=0.0,   save_rate=0.05),
    "P4 - Low touch":       dict(contact=0.5,  share=0.00, lo=0.0,  hi=0.0,   save_rate=0.00),
}

RANDOM_STATE = 42
