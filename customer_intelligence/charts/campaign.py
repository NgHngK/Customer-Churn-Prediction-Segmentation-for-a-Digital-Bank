import matplotlib.pyplot as plt
import pandas as pd

from customer_intelligence import config
from customer_intelligence.charts.data import CIData
from customer_intelligence.charts.style import PRIORITY_COLORS, TEXT, TEXT_2, TIERS, eur
from customer_intelligence.rules.priority import PRIORITY_MATRIX


def kpi_tiles(d: CIData):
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


def risk_value_matrix(d: CIData):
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
