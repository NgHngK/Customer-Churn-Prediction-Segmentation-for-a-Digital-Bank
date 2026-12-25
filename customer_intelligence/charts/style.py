import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
PERSONA_COLORS = {
    "Mainstream Active Customers": "#257de0",
    "Dormant Customers": "#f47230",
    "Declining Customers": "#f2a600",
    "Engaged Core Customers": "#257de0",
    "Light-use Customers": "#00b894",
    "App-only Browsers": "#6a4ce2",
    "Offline Transactors": "#8d6e63",
}
PRIORITIES = ["P1 - Save now", "P2 - Save efficiently", "P3 - Nurture", "P4 - Low touch"]
PRIORITY_COLORS = dict(zip(PRIORITIES, ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3"]))
TIERS = ["High", "Medium", "Low"]
FEATURE_NAMES = {
    "recency_days": "Recency (days)",
    "avg_monthly_tx_2025": "Transactions / month",
    "avg_monthly_amount_2025": "Transaction value / month",
    "avg_monthly_logins_2025": "App logins / month",
    "mobile_tx_share": "Mobile transaction share",
    "tx_trend_slope_12m": "12-month transaction trend",
    "tx_q4_vs_q3_ratio": "Transactions Q4 / Q3",
    "avg_monthly_complaints": "Complaints / month",
    "login_trend_slope_12m": "12-month login trend",
    "failed_tx_rate": "Failed transaction rate",
    "avg_payment": "Avg transaction value",
    "tx_cv_12m": "Transaction volatility (CV)",
    "net_cashflow_12m": "Net cash flow (12 months)",
    "credit_score": "Credit score",
    "tenure": "Tenure (years)",
    "balance": "Balance",
    "products_number": "Number of products",
    "credit_card": "Has credit card",
    "active_member": "Active member",
    "age": "Age",
    "balance_to_income": "Balance / income",
}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "legend.frameon": False,
})

eur = FuncFormatter(lambda v, _: f"€{v / 1e6:.1f}M" if abs(v) >= 1e6
                    else f"€{v / 1e3:.0f}k" if abs(v) >= 1e3 else f"€{v:.0f}")


def persona_legend(ax, d, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, color=d.color(p)) for p in d.personas]
    ax.legend(handles, d.personas, **kw)
