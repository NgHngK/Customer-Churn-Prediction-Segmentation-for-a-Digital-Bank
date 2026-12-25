import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from customer_intelligence import config
from customer_intelligence.charts.data import CIData
from customer_intelligence.charts.style import PRIORITIES, PRIORITY_COLORS, TEXT, TEXT_2, persona_legend


def persona_shares(d: CIData):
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


def persona_priority(d: CIData):
    ct = pd.crosstab(d.df["persona"], d.df["priority"]).reindex(index=d.personas, columns=PRIORITIES).fillna(0)
    share = ct.div(ct.sum(axis=1), axis=0)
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
        ok = n[p] >= 30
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
    persona_legend(fig, d, loc="lower center", ncol=len(d.personas), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    return fig


def churn_drivers(d: CIData):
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
    if "rfm_segment" in df:
        factors["RFM group"] = df["rfm_segment"].replace({
            "High value, cooling": "High value,\ncooling", "Recent, low value": "Recent,\nlow value",
            "Champions": "Cham-\npions", "Hibernating": "Hiber-\nnating"})
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for ax in axes.flat[len(factors):]:
        ax.axis("off")
    for ax, (title, key) in zip(axes.flat, factors.items()):
        grouped = df.groupby([key, "persona"], observed=True)["churn_probability"]
        g = grouped.mean().where(grouped.size() >= 30).unstack()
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
    persona_legend(fig, d, loc="lower center", ncol=len(d.personas), bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    return fig
