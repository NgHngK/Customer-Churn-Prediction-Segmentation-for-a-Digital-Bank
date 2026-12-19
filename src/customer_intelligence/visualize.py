import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.decomposition import PCA

from src.customer_intelligence import config, models_bridge
from src.customer_intelligence.data_sources import add_model_features
from src.customer_intelligence.prioritization import PRIORITY_MATRIX

FIGURE_ROOT = config.OUTPUT_ROOT.parent / "result"

# ------------------------------------------------------------------ style
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
PERSONA_COLORS = {  # categorical slots in fixed order, follow the persona
    "Mainstream Active Customers": "#257de0",
    "Dormant Customers": "#f47230",
    "Engaged Core Customers": "#257de0",
    "Light-use Customers": "#00b894",
    "App-only Browsers": "#6a4ce2",
    "Offline Transactors": "#f2a600",
}
PRIORITIES = ["P1 - Save now", "P2 - Save efficiently", "P3 - Nurture", "P4 - Low touch"]
PRIORITY_COLORS = dict(zip(PRIORITIES, ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3"]))
TIERS = ["High", "Medium", "Low"]

FEATURE_NAMES = {  # features selected by models/clustering
    "recency_days": "Recency (days)",
    "avg_monthly_tx_2025": "Transactions / month",
    "avg_monthly_amount_2025": "Transaction value / month",
    "avg_monthly_logins_2025": "App logins / month",
    "mobile_tx_share": "Mobile transaction share",
    "tx_trend_slope_12m": "12-month transaction trend",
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


# ------------------------------------------------------------------- data
@dataclass
class CIData:
    source: str
    df: pd.DataFrame            # one row per customer (no churn label)
    kpis: pd.DataFrame
    priority: pd.DataFrame
    profiles: pd.DataFrame
    features: pd.DataFrame      # raw clustering features per customer
    processed: np.ndarray       # matrix K-Means was trained on

    @property
    def personas(self) -> list[str]:
        order = self.df.groupby("persona")["avg_monthly_logins_2025"].mean()
        return order.sort_values(ascending=False).index.tolist()

    def color(self, persona: str) -> str:
        base = persona.rstrip("0123456789 ")
        return PERSONA_COLORS.get(base, "#888888")


def load(source: str = config.DEFAULT_SOURCE) -> CIData:
    src = config.SOURCES[source]
    out = src["output_dir"]
    if not src["dataset"].is_file():
        raise FileNotFoundError(
            f"{src['dataset']} not found: run "
            f"`python -m src.customer_intelligence.pipeline --data {source}` first")
    df = pd.read_csv(src["dataset"], dtype={"customer_id": str})

    raw = add_model_features(pd.read_csv(src["input"]).drop(columns="churn"))
    raw["customer_id"] = raw["customer_id"].astype(str)
    names = models_bridge.selected_clustering()["features"]
    processed = models_bridge.clustering_matrix(raw)

    extra = [c for c in raw.columns if c not in df.columns]
    df = df.merge(raw[["customer_id"] + extra], on="customer_id", how="left",
                  validate="one_to_one")
    features = df[names]
    return CIData(
        source=source, df=df, features=features, processed=processed,
        kpis=pd.read_csv(out / "kpi_summary.csv", index_col=0),
        priority=pd.read_csv(out / "priority_summary.csv", index_col=0).reindex(PRIORITIES),
        profiles=pd.read_csv(out / "segment_profiles.csv"),
    )


def _legend_personas(ax, d: CIData, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, color=d.color(p)) for p in d.personas]
    ax.legend(handles, d.personas, **kw)


# ================================= 1. What are the behavioural segments?
def segment_size(d: CIData):
    """How many customers are in each segment?"""
    counts = d.df["persona"].value_counts().reindex(d.personas)
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.5 * len(counts)))
    ax.barh(counts.index, counts.values, color=[d.color(p) for p in counts.index], height=0.55)
    for y, v in enumerate(counts.values):
        ax.text(v, y, f"  {v:,} ({v / len(d.df):.0%})", va="center", color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Customers")
    ax.set_title("Customers per segment")
    return fig


def behaviour_zscore(d: CIData):
    """On which clustering features does each segment differ from the average?"""
    feats = d.features
    z = (feats.groupby(d.df["persona"]).mean() - feats.mean()) / feats.std()
    z = z.reindex(d.personas)
    order = z.abs().max().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 1.6 + 0.36 * len(order)))
    y = np.arange(len(order))
    h = 0.8 / len(z)
    for i, (persona, row) in enumerate(z.iterrows()):
        ax.barh(y + (i - (len(z) - 1) / 2) * h, row[order], height=h * 0.9,
                color=d.color(persona), label=persona)
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.set_yticks(y, [FEATURE_NAMES.get(c, c) for c in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference from the portfolio average (standard deviations)")
    ax.set_title(f"{len(order)} clustering features: segment mean vs portfolio mean")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2)
    return fig


def persona_naming_rule(d: CIData, sample: int = 3000):
    """Why are the personas named this way? Rule: dormant share first, then activity vs the average."""
    # every small segment in full, the large ones sampled, so both are visible
    df = pd.concat([g.sample(min(sample, len(g)), random_state=0)
                    for _, g in d.df.groupby("persona")])
    mx = d.df["avg_monthly_logins_2025"].mean()
    tol = config.PERSONA_TOLERANCE
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axvspan(mx * (1 - tol), mx * (1 + tol), color=GRID, alpha=0.6, lw=0)
    for p in d.personas:
        s = df[df["persona"] == p]
        ax.scatter(s["avg_monthly_logins_2025"], s["recency_days"], s=8,
                   alpha=0.3, color=d.color(p), lw=0)
    g = d.df.groupby("persona")
    centres = g[["avg_monthly_logins_2025", "recency_days", "is_dormant"]].mean()
    for p, (cx, cy, dormant) in centres.reindex(d.personas).iterrows():
        ax.scatter(cx, cy, s=180, color=d.color(p), edgecolor="white", lw=2, zorder=5)
        ax.annotate(f"Centroid: {p}\n{cx:.1f} logins / month, {cy:.0f} days since last\n"
                    f"transaction, {dormant:.1%} dormant", (cx, cy),
                    xytext=(14, 8), textcoords="offset points", fontsize=9, color=TEXT,
                    fontweight="bold", zorder=6)
    ax.axvline(mx, color=TEXT_2, ls="--", lw=1)
    ax.axhline(60, color=TEXT_2, ls="--", lw=1)
    xmax = d.df["avg_monthly_logins_2025"].quantile(0.99)
    ymax = d.df["recency_days"].max() * 1.03
    ax.set_xlim(0, xmax)
    ax.set_ylim(-4, ymax)
    ax.text(mx, ymax, f" avg = {mx:.1f} (band: ±{tol:.0%})", color=TEXT_2, fontsize=8, va="top")
    ax.text(xmax, 62, "dormant: more than 60 days without a transaction ", color=TEXT_2,
            fontsize=8, ha="right", va="bottom")
    ax.set_xlabel("App logins / month")
    ax.set_ylabel("Days since last transaction")
    ax.set_title("Persona naming rule: mostly dormant, or activity close to the average")
    _legend_personas(ax, d, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)
    return fig


def behaviour_distributions(d: CIData):
    """Distribution of the main behavioural features by segment."""
    cols = ["avg_monthly_logins_2025", "avg_monthly_tx_2025", "avg_monthly_amount_2025",
            "recency_days", "mobile_tx_share", "tx_trend_slope_12m"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.flat, cols):
        data = [d.df.loc[d.df["persona"] == p, col].dropna() for p in d.personas]
        bp = ax.boxplot(data, vert=False, showfliers=False, patch_artist=True, widths=0.5,
                        medianprops=dict(color=TEXT, lw=1.5))
        for patch, p in zip(bp["boxes"], d.personas):
            patch.set(facecolor=d.color(p), alpha=0.85, edgecolor="white")
        ax.set_yticks(range(1, len(d.personas) + 1), [""] * len(d.personas))
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(FEATURE_NAMES.get(col, col), fontsize=10)
    fig.suptitle("Behavioural feature distributions by segment (box = P25–P75, line = median)",
                 x=0.01, ha="left", fontweight="bold")
    _legend_personas(fig, d, loc="lower center", ncol=len(d.personas), bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return fig


def profile_bars(d: CIData):
    """Beyond behaviour, how do the segments differ in profile?"""
    items = {"active_member": ("active_member rate", True),
             "credit_card": ("Credit card holders", True),
             "products_number": ("Avg number of products", False),
             "balance": ("Avg balance", False),
             "estimated_salary": ("Avg salary", False),
             "age": ("Avg age", False)}
    means = d.df.groupby("persona")[list(items)].mean().reindex(d.personas)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5))
    for ax, (col, (title, pct)) in zip(axes.flat, items.items()):
        vals = means[col]
        ax.bar(range(len(vals)), vals, color=[d.color(p) for p in vals.index], width=0.6)
        for x, v in enumerate(vals):
            label = f"{v:.0%}" if pct else (eur(v, None) if col in ("balance", "estimated_salary")
                                            else f"{v:.2f}" if v < 10 else f"{v:.1f}")
            ax.text(x, v, label, ha="center", va="bottom", fontsize=9)
        ax.set_xticks([])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, vals.max() * 1.2)
        if pct:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        elif col in ("balance", "estimated_salary"):
            ax.yaxis.set_major_formatter(eur)
    fig.suptitle("Customer profile by segment", x=0.01, ha="left", fontweight="bold")
    _legend_personas(fig, d, loc="lower center", ncol=len(d.personas), bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return fig


def pca_scatter(d: CIData, sample: int = 4000):
    """Are the segments well separated? (2D PCA on the exact matrix K-Means used)"""
    xy = PCA(n_components=2, random_state=0).fit(d.processed)
    pts = xy.transform(d.processed)
    idx = np.random.default_rng(0).choice(len(pts), min(sample, len(pts)), replace=False)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for p in d.personas:
        m = (d.df["persona"].values[idx] == p)
        ax.scatter(pts[idx][m, 0], pts[idx][m, 1], s=8, alpha=0.35, color=d.color(p), lw=0, label=p)
    v = xy.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({v[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({v[1]:.0%} of variance)")
    ax.set_title("Customers on the first 2 principal components of the clustering features")
    _legend_personas(ax, d, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    return fig


# ===================================================================== 2. KPI
def kpi_tiles(d: CIData):
    """Main portfolio and campaign KPIs."""
    k = d.kpis
    a, h = k["contact_every_tier"], k["high_priority_only"]
    horizon = "next quarter" if config.SOURCES[d.source]["periods_per_year"] == 4 else "1 year"
    tiles = [
        ("Predicted churn", f"{a['predicted_churn_rate']:.1%}", f"≈ {a['expected_churners']:,.0f} customers ({horizon})"),
        ("Total CLV (5 years)", eur(a["total_clv"], None), f"avg €{a['avg_clv']:,.0f} / customer"),
        ("Expected value loss", eur(a["expected_value_loss"], None), "= Σ p × potential CLV"),
        ("High-priority customers", f"{h['campaign_customers']:,.0f}", f"avg predicted churn {h['campaign_predicted_churn_rate']:.0%}"),
        ("Campaign cost", eur(h["retention_cost"], None), f"{h['expected_customers_saved']:,.0f} customers expected to be saved"),
        ("Campaign ROI", f"{h['campaign_roi']:.2f}×", f"value saved {eur(h['expected_value_saved'], None)}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 3.6))
    for ax, (label, value, sub) in zip(axes.flat, tiles):
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color="#f5f5f5", zorder=0))
        ax.text(0.06, 0.78, label, color=TEXT_2, fontsize=10, transform=ax.transAxes)
        ax.text(0.06, 0.38, value, color=TEXT, fontsize=22, fontweight="bold", transform=ax.transAxes)
        ax.text(0.06, 0.12, sub, color=TEXT_2, fontsize=9, transform=ax.transAxes)
    fig.suptitle(f"Portfolio KPIs and the high-priority campaign ({d.source})",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def priority_overview(d: CIData):
    """How many customers, how much value and what ROI in each priority level?"""
    p = d.priority
    labels = [x.split(" - ")[0] for x in p.index]
    colors = [PRIORITY_COLORS[x] for x in p.index]
    panels = [("Customers", p["customers"], lambda v: f"{v:,.0f}"),
              ("Expected value loss", p["expected_value_loss"], lambda v: eur(v, None)),
              ("Retention cost", p["retention_cost"], lambda v: eur(v, None)),
              ("ROI = (value saved − cost) / cost", p["roi"].where(p["expected_value_saved"] > 0),
               lambda v: "—" if pd.isna(v) else f"{v:.1f}×")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (title, vals, fmt) in zip(axes, panels):
        ax.bar(range(len(vals)), vals.fillna(0), color=colors, width=0.6)
        for x, v in enumerate(vals):
            ax.text(x, 0 if pd.isna(v) else v, fmt(v), ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(range(len(vals)), labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, vals.max() * 1.18)
        if "€" in fmt(1000.0):
            ax.yaxis.set_major_formatter(eur)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Customers, value and budget by priority level\n"
                 "P1 Save now · P2 Save efficiently · P3 Nurture · P4 Low touch",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def campaign_comparison(d: CIData):
    """Contacting every tier vs the high-priority group only."""
    k = d.kpis
    rows = [("Customers contacted", "campaign_customers", lambda v: f"{v:,.0f}"),
            ("Retention cost", "retention_cost", lambda v: eur(v, None)),
            ("Customers expected to be saved", "expected_customers_saved", lambda v: f"{v:,.0f}"),
            ("Expected CLV saved", "expected_value_saved", lambda v: eur(v, None))]
    names = {"contact_every_tier": "Contact every tier (P1–P4)", "high_priority_only": "High-priority only"}
    colors = {"contact_every_tier": "#84b9f3", "high_priority_only": "#1b64be"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, (title, key, fmt) in zip(axes, rows):
        vals = k.loc[key]
        ax.bar(range(2), vals, color=[colors[c] for c in vals.index], width=0.6)
        for x, v in enumerate(vals):
            ax.text(x, v, fmt(v), ha="center", va="bottom", fontsize=9)
        ax.set_xticks([])
        ax.set_ylim(0, vals.max() * 1.18)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
        if "€" in fmt(1000.0):
            ax.yaxis.set_major_formatter(eur)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in names]
    fig.legend(handles, names.values(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Two campaign options: contact every tier vs high-priority only",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


# ========================================================== 3. Persona × KPI
def persona_shares(d: CIData):
    """What share of customers, CLV, expected value loss and budget does each persona hold?"""
    g = d.df.groupby("persona")
    shares = pd.DataFrame({
        "% of customers": g.size() / len(d.df),
        "% of total CLV": g["clv"].sum() / d.df["clv"].sum(),
        "% of expected value loss": g["expected_value_loss"].sum() / d.df["expected_value_loss"].sum(),
        "% of high-priority customers": g["is_high_priority"].sum() / d.df["is_high_priority"].sum(),
        "% of retention budget": g["retention_cost"].sum() / d.df["retention_cost"].sum(),
    }).reindex(d.personas)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(shares.shape[1])
    w = 0.8 / len(shares)
    for i, (p, row) in enumerate(shares.iterrows()):
        pos = x + (i - (len(shares) - 1) / 2) * w
        ax.bar(pos, row, width=w * 0.92, color=d.color(p), label=p)
        for xx, v in zip(pos, row):
            ax.text(xx, v, f"{v:.0%}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, [" ".join(c.split()[:-2 if "value" in c else -1]) + "\n"
                      + " ".join(c.split()[-2 if "value" in c else -1:]) for c in shares.columns])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, shares.values.max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.set_title("Each persona's share of customers, value and risk")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2)
    return fig


def churn_distribution(d: CIData):
    """Distribution of predicted churn probability by persona, with risk thresholds."""
    fig, ax = plt.subplots(figsize=(9, 4))
    bins = np.linspace(0, 1, 41)
    for p in d.personas:
        s = d.df.loc[d.df["persona"] == p, "churn_probability"]
        ax.hist(s, bins=bins, histtype="step", lw=2, color=d.color(p), density=True,
                label=f"{p} (avg {s.mean():.1%})")
    top = ax.get_ylim()[1]
    for t, name, y in [(config.MEDIUM_RISK_THRESHOLD, "Medium", top), (config.HIGH_RISK_THRESHOLD, "High", top * 0.9)]:
        ax.axvline(t, color=TEXT_2, ls="--", lw=1)
        ax.text(t, y, f" {name} risk from {t:.0%}", color=TEXT_2, fontsize=8, va="top")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Density")
    ax.set_title("Predicted churn probability by persona")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.85))
    return fig


def risk_value_matrix(d: CIData):
    """Risk × value matrix and the matching priority level."""
    m = pd.crosstab(d.df["risk_tier"], d.df["value_tier"]).reindex(index=TIERS, columns=TIERS).fillna(0)
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.imshow(m.values, cmap="Blues", vmin=0, vmax=m.values.max() * 1.15)
    for i, r in enumerate(TIERS):
        for j, v in enumerate(TIERS):
            n = int(m.loc[r, v])
            pr = PRIORITY_MATRIX.get((r, v), "P4 - Low touch").split(" - ")[0]
            dark = n > m.values.max() * 0.55
            ax.text(j, i, f"{n:,}\n{pr}", ha="center", va="center", fontsize=11,
                    color="white" if dark else TEXT, fontweight="bold")
    ax.set_xticks(range(3), TIERS)
    ax.set_yticks(range(3), TIERS)
    ax.set_xlabel("Value tier (potential CLV)")
    ax.set_ylabel("Risk tier (predicted churn)")
    ax.grid(False)
    ax.set_title("Customers by risk × value, with priority level")
    return fig


def persona_priority(d: CIData):
    """How many customers of each persona are in each priority level?"""
    ct = pd.crosstab(d.df["persona"], d.df["priority"]).reindex(index=d.personas, columns=PRIORITIES).fillna(0)
    share = ct.div(ct.sum(axis=1), axis=0)  # shares: segments differ a lot in size
    labels = [f"{p}\n(n = {int(n):,})" for p, n in ct.sum(axis=1).items()]
    fig, ax = plt.subplots(figsize=(10, 1.6 + 0.6 * len(ct)))
    left = np.zeros(len(ct))
    for pr in PRIORITIES:
        vals = share[pr].values
        ax.barh(labels, vals, left=left, color=PRIORITY_COLORS[pr], height=0.6,
                edgecolor="white", lw=2, label=pr)
        for y, (l, v, n) in enumerate(zip(left, vals, ct[pr])):
            if v > 0.03:
                ax.text(l + v / 2, y, f"{int(n):,}\n{v:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if pr != "P4 - Low touch" else TEXT)
        left += vals
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of the persona's customers")
    ax.set_title("Priority level mix within each persona")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.25), ncol=4)
    return fig


def balance_tier_value(d: CIData):
    """Within each persona, which balance level holds the expected value loss?"""
    # zero balance + tertiles of the positive balances (the two sources have
    # very different balance distributions, so fixed cut-offs do not fit both)
    pos = d.df.loc[d.df["balance"] > 0, "balance"]
    q1, q2 = pos.quantile([1 / 3, 2 / 3])
    k = lambda v: f"€{v / 1e3:.0f}k"
    bins = [-1, 0, q1, q2, np.inf]
    labels = ["0", f"≤ {k(q1)}", f"{k(q1)}–{k(q2)}", f"> {k(q2)}"]
    tier = pd.cut(d.df["balance"], bins, labels=labels)
    loss = d.df.groupby([tier, "persona"], observed=False)["expected_value_loss"].sum().unstack()
    loss = (loss / d.df["expected_value_loss"].sum()).reindex(columns=d.personas).fillna(0)
    churn = d.df.groupby([tier, "persona"], observed=False)["churn_probability"].mean().unstack().reindex(columns=d.personas)
    n = d.df.groupby([tier, "persona"], observed=False).size().unstack().reindex(columns=d.personas).fillna(0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(labels))
    w = 0.8 / len(d.personas)
    for i, p in enumerate(d.personas):
        pos = x + (i - (len(d.personas) - 1) / 2) * w
        axes[0].bar(pos, loss[p], width=w * 0.92, color=d.color(p), label=p)
        for xx, v in zip(pos, loss[p]):
            axes[0].text(xx, v, f"{v:.0%}", ha="center", va="bottom", fontsize=8.5)
        ok = n[p] >= 30  # hide churn for tiny groups
        axes[1].bar(pos[ok.values], churn[p][ok], width=w * 0.92, color=d.color(p))
        for xx, v in zip(pos[ok.values], churn[p][ok]):
            axes[1].text(xx, v, f"{v:.0%}", ha="center", va="bottom", fontsize=8.5)
    for ax, title in zip(axes, ["% of expected value loss", "Avg predicted churn (groups ≥ 30 customers)"]):
        ax.set_xticks(x, labels)
        ax.set_xlabel("Balance (0, then 3 equal-sized groups of customers with a balance)")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Expected value loss and predicted churn by balance level and persona",
                 x=0.01, ha="left", fontweight="bold")
    _legend_personas(fig, d, loc="lower center", ncol=len(d.personas), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return fig


def churn_drivers(d: CIData):
    """Predicted churn by factors outside the segmentation, split by persona."""
    df = d.df
    factors = {
        "Country": df["country"],
        "Age group": pd.cut(df["age"], [0, 30, 40, 50, 60, 120], labels=["≤30", "31–40", "41–50", "51–60", ">60"]),
        "Number of products": df["products_number"].astype(str),
        "Complaints (12 months)": df["complaints_12m"].clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"}),
        "Transaction trend": (df["tx_trend_slope_12m"] < 0).map(
            {True: "Declining", False: "Rising / stable"}).where(df["tx_trend_slope_12m"].notna()),
        "Gender": df["gender"],
        "Complaint satisfaction (avg CSAT)": pd.cut(
            df["avg_csat_score"], [0, 2, 3, 4, 5], labels=["≤2", "2–3", "3–4", "4–5"]
        ).cat.add_categories("No rating").fillna("No rating"),
    }
    if "rfm_segment" in df:  # only in final_features.csv
        factors["RFM group"] = df["rfm_segment"].replace({
            "High value, cooling": "High value,\ncooling", "Recent, low value": "Recent,\nlow value",
            "Champions": "Cham-\npions", "Hibernating": "Hiber-\nnating"})
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for ax in axes.flat[len(factors):]:
        ax.axis("off")
    for ax, (title, key) in zip(axes.flat, factors.items()):
        grouped = df.groupby([key, "persona"], observed=True)["churn_probability"]
        g = grouped.mean().where(grouped.size() >= 30).unstack()  # hide tiny groups
        g = g.reindex(columns=d.personas)
        x = np.arange(len(g))
        w = 0.8 / len(d.personas)
        for i, p in enumerate(d.personas):
            ax.bar(x + (i - (len(d.personas) - 1) / 2) * w, g[p], width=w * 0.92, color=d.color(p))
        overall = df.groupby(key, observed=True)["churn_probability"].mean().reindex(g.index)
        ax.scatter(x, overall, color=TEXT, marker="_", s=300, lw=2, zorder=5)
        ax.set_xticks(x, g.index)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Avg predicted churn by factor and persona (black line = whole group; bars need ≥ 30 customers)",
                 x=0.01, ha="left", fontweight="bold")
    _legend_personas(fig, d, loc="lower center", ncol=len(d.personas), bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    return fig


ALL_FIGURES = [
    segment_size, behaviour_zscore, persona_naming_rule, behaviour_distributions,
    profile_bars, pca_scatter, kpi_tiles, priority_overview, campaign_comparison,
    persona_shares, churn_distribution, risk_value_matrix, persona_priority,
    balance_tier_value, churn_drivers,
]


def save_all(source: str = config.DEFAULT_SOURCE) -> list:
    d = load(source)
    out = FIGURE_ROOT / source
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, fn in enumerate(ALL_FIGURES, 1):
        fig = fn(d)
        path = out / f"{i:02d}_{fn.__name__}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=sorted(config.SOURCES), default=config.DEFAULT_SOURCE)
    paths = save_all(parser.parse_args().data)
    print(f"Saved {len(paths)} figures to {paths[0].parent}")


if __name__ == "__main__":
    main()
