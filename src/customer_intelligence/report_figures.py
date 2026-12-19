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
DATASETS = {"merged": "Final dataset", "synthetic": "Synthetic dataset"}


def segments(data: dict, top: int = 8):
    """One row per dataset: strongest feature differences, then portfolio shares."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), width_ratios=[1.1, 1])
    for (a, b), (source, d), letters in zip(axes, data.items(), ("ab", "cd")):
        z = ((d.features.groupby(d.df["persona"]).mean() - d.features.mean()) / d.features.std()).reindex(d.personas)
        cols = z.abs().max().nlargest(top).index[::-1]
        g = d.df.groupby("persona")
        shares = pd.DataFrame({
            "Customers": g.size() / len(d.df),
            "Total CLV": g["clv"].sum() / d.df["clv"].sum(),
            "Expected\nvalue loss": g["expected_value_loss"].sum() / d.df["expected_value_loss"].sum(),
            "High-priority\ncustomers": g["is_high_priority"].sum() / d.df["is_high_priority"].sum(),
        }).reindex(d.personas)
        y, x, h = np.arange(top), np.arange(shares.shape[1]), 0.38
        for i, p in enumerate(d.personas):
            a.barh(y + (0.5 - i) * h, z.loc[p, cols], height=h * 0.92, color=d.color(p), label=p)
            bars = b.barh(x + (i - 0.5) * 0.4, shares.loc[p], height=0.37, color=d.color(p))
            b.bar_label(bars, [f"{v:.0%}" for v in shares.loc[p]], fontsize=8, padding=2)
        a.axvline(0, color=viz.TEXT_2, lw=0.8)
        a.set_yticks(y, [viz.FEATURE_NAMES[c] for c in cols])
        a.grid(axis="y", visible=False)
        a.set_xlabel("Difference from portfolio mean (SD)")
        a.set_title(f"({letters[0]}) {DATASETS[source]}", fontsize=9)
        b.set_title(f"({letters[1]}) {DATASETS[source]}", fontsize=9)
        b.set_yticks(x, shares.columns)
        b.invert_yaxis()
        b.xaxis.set_major_formatter(PercentFormatter(1))
        b.set_xlim(0, 1.15)
        b.set_xticks([0, 0.25, 0.5, 0.75, 1])
        b.grid(axis="y", visible=False)
        b.set_xlabel("Share of portfolio")
        a.legend(loc="upper left", bbox_to_anchor=(-0.3, -0.2), ncol=2)
    fig.tight_layout(h_pad=1.5)
    return fig


def risk_value(data: dict):
    level = np.array([[int(PRIORITY_MATRIX.get((r, v), "P4")[1]) for v in viz.TIERS] for r in viz.TIERS])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, letter, (source, d) in zip(axes, "ab", data.items()):
        m = pd.crosstab(d.df["risk_tier"], d.df["value_tier"]).reindex(index=viz.TIERS, columns=viz.TIERS).fillna(0)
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
        ax.set_title(f"({letter}) {DATASETS[source]}", fontsize=9)
    axes[0].set_ylabel("Risk tier (predicted churn)")
    fig.tight_layout()
    return fig


def targeting_curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, letter, source in zip(axes, "ab", DATASETS):
        df = robustness.unseen(robustness.load(source))
        table = pd.read_csv(robustness.OUT / source / "targeting.csv")
        value = (df["churn"] * df["clv_potential"]).to_numpy()
        share = np.arange(1, len(df) + 1) / len(df)
        for name, score in robustness.rankings(df).items():
            label, color, ls = STRATEGY_STYLE[name]
            ax.plot(share, value[np.argsort(-score, kind="stable")].cumsum() / value.sum(),
                    color=color, ls=ls, lw=2, label=label)
            t = table[table["strategy"] == name]
            ax.errorbar(t["share"], t["captured"], yerr=[t["captured"] - t["lo"], t["hi"] - t["captured"]],
                        fmt="o", ms=3, color=color, capsize=2.5, lw=1)
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, label="Random")
        ax.set_xlim(0, 0.6)
        ax.set_ylim(0, 1.02)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("Customers contacted")
        ax.set_title(f"({letter}) {DATASETS[source]}", fontsize=9)
    axes[0].set_ylabel("Churners' value captured")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07))
    return fig


def sensitivity_plot():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    order = None
    for ax, letter, source in zip(axes, "ab", DATASETS):
        table = pd.read_csv(robustness.OUT / source / "sensitivity.csv", keep_default_na=False)
        base = table.loc[table["side"] == "base", "roi"].iloc[0]
        t = table[table["side"] != "base"].pivot(index="assumption", columns="side", values=["roi", "value"])
        if order is None:
            order = (t["roi"]["high"] - t["roi"]["low"]).abs().astype(float).sort_values().index
        t = t.loc[order]
        for y, (_, r) in enumerate(t.iterrows()):
            for side, color in (("low", "#f47230"), ("high", "#1b64be")):
                roi = r["roi"][side]
                ax.barh(y, roi - base, left=base, height=0.55, color=color)
                right = roi > base
                ax.annotate(r["value"][side].replace("x", "×").replace(" years", "y"), (roi, y),
                            xytext=(3 if right else -3, 0), textcoords="offset points", va="center", zorder=5,
                            bbox=dict(fc="white", ec="none", pad=0.6),
                            ha="left" if right else "right", fontsize=7.5)
        ax.plot([base, base], [-0.6, len(t) - 0.55], color=viz.TEXT, lw=1)
        ax.axvline(0, color=viz.TEXT_2, lw=1, ls="--")
        ax.text(base, len(t) - 0.45, f"baseline {base:.2f}", fontsize=8, ha="center", va="bottom")
        ax.set_yticks(range(len(t)), t.index)
        lo, hi = t["roi"].to_numpy(dtype=float).min(), t["roi"].to_numpy(dtype=float).max()
        ax.set_xlim(min(-0.02 * hi, lo - 0.17 * hi), hi * 1.17)
        ax.set_ylim(-0.6, len(t) + 0.1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Campaign ROI")
        ax.set_title(f"({letter}) {DATASETS[source]}", fontsize=9)
    fig.tight_layout()
    return fig


def main() -> None:
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    OUT.mkdir(parents=True, exist_ok=True)
    data = {source: viz.load(source) for source in DATASETS}
    for name, fig in {"ci_segments": segments(data), "ci_risk_value": risk_value(data),
                      "ci_targeting": targeting_curves(), "ci_sensitivity": sensitivity_plot()}.items():
        fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    print(f"Saved 4 figures to {OUT}")


if __name__ == "__main__":
    main()
