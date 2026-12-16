"""Vector figures for the LaTeX section (customer_intelligence/latex/figures/).

    python -m src.customer_intelligence.report_figures

Run the pipeline and src.customer_intelligence.robustness first. Figures carry
no title: the LaTeX caption describes them.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src.customer_intelligence import config, robustness
from src.customer_intelligence import visualize as viz
from src.customer_intelligence.prioritization import PRIORITY_MATRIX

OUT = config.OUTPUT_ROOT.parent / "latex" / "figures"
STRATEGY_STYLE = {  # colour + line style, so the lines stay readable in greyscale
    "Churn x CLV": ("Churn × CLV", "#1b64be", "-"),
    "Churn only": ("Churn only", "#f47230", "--"),
    "CLV only": ("CLV only", "#00b894", "-."),
    "Segment only": ("Segment only", "#6a4ce2", ":"),
}


def segments(d: viz.CIData, top: int = 8):
    """(a) strongest feature differences, (b) share of customers, value and risk."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), width_ratios=[1.1, 1])
    z = ((d.features.groupby(d.df["persona"]).mean() - d.features.mean()) / d.features.std()).reindex(d.personas)
    cols = z.abs().max().nlargest(top).index[::-1]
    y, h = np.arange(top), 0.38
    g = d.df.groupby("persona")
    shares = pd.DataFrame({
        "Customers": g.size() / len(d.df),
        "Total CLV": g["clv"].sum() / d.df["clv"].sum(),
        "Expected\nvalue loss": g["expected_value_loss"].sum() / d.df["expected_value_loss"].sum(),
        "High-priority\ncustomers": g["is_high_priority"].sum() / d.df["is_high_priority"].sum(),
    }).reindex(d.personas)
    x = np.arange(shares.shape[1])
    for i, p in enumerate(d.personas):
        a.barh(y + (0.5 - i) * h, z.loc[p, cols], height=h * 0.92, color=d.color(p), label=p)
        bars = b.barh(x + (i - 0.5) * 0.4, shares.loc[p], height=0.37, color=d.color(p))
        b.bar_label(bars, [f"{v:.0%}" for v in shares.loc[p]], fontsize=8, padding=2)
    a.axvline(0, color=viz.TEXT_2, lw=0.8)
    a.set_yticks(y, [viz.FEATURE_NAMES[c] for c in cols])
    a.grid(axis="y", visible=False)
    a.set_xlabel("Difference from portfolio mean (SD)\n(a)")
    b.set_yticks(x, shares.columns)
    b.invert_yaxis()
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.set_xlim(0, 1.15)
    b.set_xticks([0, 0.25, 0.5, 0.75, 1])
    b.grid(axis="y", visible=False)
    b.set_xlabel("Share of portfolio\n(b)")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    return fig


def risk_value(d: viz.CIData):
    m = pd.crosstab(d.df["risk_tier"], d.df["value_tier"]).reindex(index=viz.TIERS, columns=viz.TIERS).fillna(0)
    level = np.array([[int(PRIORITY_MATRIX.get((r, v), "P4")[1]) for v in viz.TIERS] for r in viz.TIERS])
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for i in range(3):
        for j in range(3):
            lv = level[i, j]
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, ec="white", lw=2,
                                       fc=viz.PRIORITY_COLORS[viz.PRIORITIES[lv - 1]]))
            ax.text(j, i, f"P{lv}\n{int(m.iloc[i, j]):,}", ha="center", va="center",
                    color=viz.TEXT if lv == 4 else "white", fontweight="bold")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.set_xticks(range(3), viz.TIERS)
    ax.set_yticks(range(3), viz.TIERS)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Value tier (potential CLV)")
    ax.set_ylabel("Risk tier (predicted churn)")
    return fig


def targeting_curve(df: pd.DataFrame, table: pd.DataFrame):
    value = (df["churn"] * df["clv_potential"]).to_numpy()
    share = np.arange(1, len(df) + 1) / len(df)
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for name, score in robustness.rankings(df).items():
        label, color, ls = STRATEGY_STYLE[name]
        ax.plot(share, value[np.argsort(-score, kind="stable")].cumsum() / value.sum(),
                color=color, ls=ls, lw=2, label=label)
        t = table[table["strategy"] == name]
        ax.errorbar(t["share"], t["captured"], yerr=[t["captured"] - t["lo"], t["hi"] - t["captured"]],
                    fmt="o", ms=3.5, color=color, capsize=2.5, lw=1)
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, label="Random")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 1.02)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Customers contacted")
    ax.set_ylabel("Churners' value captured")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    return fig


def sensitivity_plot(table: pd.DataFrame):
    base = table.loc[table["side"] == "base", "roi"].iloc[0]
    t = table[table["side"] != "base"].pivot(index="assumption", columns="side", values=["roi", "value"])
    t = t.loc[(t["roi"]["high"] - t["roi"]["low"]).abs().astype(float).sort_values().index]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for y, (name, r) in enumerate(t.iterrows()):
        for side, color in (("low", "#f47230"), ("high", "#1b64be")):
            roi = r["roi"][side]
            ax.barh(y, roi - base, left=base, height=0.55, color=color)
            right = roi > base
            ax.annotate(f"{r['value'][side].replace('x', '×')}", (roi, y), xytext=(4 if right else -4, 0),
                        textcoords="offset points", va="center", ha="left" if right else "right", fontsize=8)
    ax.plot([base, base], [-0.6, len(t) - 0.55], color=viz.TEXT, lw=1)
    ax.axvline(0, color=viz.TEXT_2, lw=1, ls="--")
    ax.text(0.08, len(t) - 0.45, "break-even", fontsize=8, color=viz.TEXT_2, va="bottom")
    ax.text(base, len(t) - 0.45, f"baseline {base:.2f}", fontsize=8, ha="center", va="bottom")
    ax.set_yticks(range(len(t)), t.index)
    ax.set_xlim(-0.3, 11)
    ax.set_ylim(-0.6, len(t) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Campaign ROI")
    return fig


def main() -> None:
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    OUT.mkdir(parents=True, exist_ok=True)
    d, df = viz.load(), robustness.load()
    targeting = pd.read_csv(robustness.OUT / "targeting.csv")
    sensitivity = pd.read_csv(robustness.OUT / "sensitivity.csv", keep_default_na=False)
    for name, fig in {"ci_segments": segments(d), "ci_risk_value": risk_value(d),
                      "ci_targeting": targeting_curve(df, targeting),
                      "ci_sensitivity": sensitivity_plot(sensitivity)}.items():
        fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    print(f"Saved 4 figures to {OUT}")


if __name__ == "__main__":
    main()
