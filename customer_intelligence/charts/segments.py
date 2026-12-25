import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.decomposition import PCA

from customer_intelligence import config
from customer_intelligence.charts.data import CIData
from customer_intelligence.charts.style import FEATURE_NAMES, GRID, TEXT, TEXT_2, eur, persona_legend


def segment_size(d: CIData):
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
    persona_legend(ax, d, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)
    return fig


def behaviour_distributions(d: CIData):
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
    persona_legend(fig, d, loc="lower center", ncol=len(d.personas), bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return fig


def profile_bars(d: CIData):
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
    persona_legend(fig, d, loc="lower center", ncol=len(d.personas), bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return fig


def pca_scatter(d: CIData, sample: int = 4000):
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
    persona_legend(ax, d, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    return fig
