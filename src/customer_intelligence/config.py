from pathlib import Path

from src.utils import DATA_PATH, PROJECT_ROOT

# ---------------------------------------------------------------- inputs
MASTER_FILE = "customer_master_clean.csv"
SEGMENTS_FILE = "customer_segments.csv"
SEGMENT_COLUMN = "kmeans_cluster"  
OUTPUT_DIR: Path = PROJECT_ROOT / "customer_intelligence" / "outputs"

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
QUARTERS_PER_YEAR = 4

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
