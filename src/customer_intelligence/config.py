from pathlib import Path

from src.utils import DATA_PATH, PROJECT_ROOT

# ---------------------------------------------------------------- inputs
MASTER_FILE = "customer_master_clean.csv"
SEGMENTS_FILE = "customer_segments.csv"
SEGMENT_COLUMN = "kmeans_cluster"
OUTPUT_DIR: Path = PROJECT_ROOT / "customer_intelligence" / "outputs"

KAGGLE_RAW_FILE: Path = PROJECT_ROOT / "data" / "raw" / "Bank Customer Churn Prediction.csv"
# Same features / k as models/clustering (preprocessing.py + train_kmeans)
CLUSTER_FEATURES = ["credit_score", "tenure", "balance", "products_number",
                    "estimated_salary", "credit_card", "active_member"]
N_CLUSTERS = 8

# Per data source: where predictions come from, where outputs go, and how many
# churn-label periods make one year (synthetic label = next quarter; the Kaggle
# label has no stated horizon, so it is treated as annual churn).
SOURCES = {
    "synthetic": dict(
        predictions_file="churn_predictions.csv",
        dataset=DATA_PATH / "customer_intelligence.csv",
        output_dir=OUTPUT_DIR,
        periods_per_year=4,
    ),
    "kaggle": dict(
        predictions_file="churn_predictions_kaggle.csv",
        dataset=DATA_PATH / "customer_intelligence_kaggle.csv",
        output_dir=OUTPUT_DIR / "kaggle",
        periods_per_year=1,
    ),
}

# ------------------------------------------- annual margin (EUR / year)
NET_INTEREST_MARGIN = 0.015       # 1.5% earned on deposit balance
TX_FEE_RATE = 0.0025              # 0.25% fee / interchange on successful tx value
REVENUE_PER_EXTRA_PRODUCT = 40.0  # each product beyond the first
CREDIT_CARD_REVENUE = 30.0        # annual card fee + interest contribution
SERVICE_COST = 25.0               # fixed cost to serve a digital customer
COMPLAINT_COST = 15.0             # handling cost per complaint ticket

# ----------------------------------------------------------------- CLV
CLV_HORIZON_YEARS = 5
DISCOUNT_RATE = 0.10
BASELINE_ANNUAL_RETENTION = 0.85  # retention of a "healthy" customer

# ------------------------------------------------------ risk / value tiers
HIGH_RISK_THRESHOLD = 0.35    # predicted next-quarter churn probability
MEDIUM_RISK_THRESHOLD = 0.15
HIGH_VALUE_QUANTILE = 0.75    # on potential CLV
LOW_VALUE_QUANTILE = 0.25

# ------------------------------------------- retention action economics
# priority -> (contact cost EUR, incentive share of annual margin,
#              min incentive, max incentive, assumed save rate)
RETENTION_ACTIONS = {
    "P1 - Save now":        dict(contact=40.0, share=0.10, lo=20.0, hi=200.0, save_rate=0.30),
    "P2 - Save efficiently": dict(contact=8.0,  share=0.05, lo=10.0, hi=60.0,  save_rate=0.20),
    "P3 - Nurture":         dict(contact=3.0,  share=0.00, lo=0.0,  hi=0.0,   save_rate=0.05),
    "P4 - Low touch":       dict(contact=0.5,  share=0.00, lo=0.0,  hi=0.0,   save_rate=0.00),
}

RANDOM_STATE = 42
