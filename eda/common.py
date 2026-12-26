from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a"
STAYED, CHURNED = BLUE, ORANGE
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f2f7fd", "#86b6ef", "#184f95"])
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#2a78d6", "#f0efec", "#e34948"])

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
                     "axes.grid": False, "grid.color": "#e6e6e6", "figure.dpi": 90})
pd.set_option("display.width", 160, "display.max_columns", 30)


def load(name, **kwargs):
    return pd.read_csv(ROOT / "data" / name, **kwargs)


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centre - half, centre + half


def churn_rate(df, by, target="churn"):
    table = df.groupby(by, observed=True)[target].agg(customers="size", churners="sum")
    table["churn_pct"] = table["churners"] / table["customers"] * 100
    low, high = wilson(table["churners"], table["customers"])
    return table.assign(low=low * 100, high=high * 100)


def rate_points(ax, table, title, overall=None, color=ORANGE):
    x = np.arange(len(table))
    ax.errorbar(x, table["churn_pct"], yerr=[table["churn_pct"] - table["low"], table["high"] - table["churn_pct"]],
                fmt="o", ms=7, color=color, lw=2, capsize=3)
    for i, value in enumerate(table["churn_pct"]):
        ax.annotate(f"{value:.1f}", (i, value), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8)
    if overall is not None:
        ax.axhline(overall, color=GRAY, ls="--", lw=1)
    ax.set_xticks(x, table.index.astype(str))
    ax.set_xlim(-0.5, len(table) - 0.3)
    ax.set_ylim(0)
    ax.set_title(title)
    ax.set_ylabel("Churn rate (%)")


def heatmap(ax, table, title, fmt="{:.0f}", cmap=SEQUENTIAL, vmin=None, vmax=None, counts=None):
    values = table.to_numpy(float)
    image = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isnan(values[i, j]):
                continue
            red, green, blue, _ = image.cmap(image.norm(values[i, j]))
            text = fmt.format(values[i, j])
            if counts is not None:
                text += f"\nn={int(counts.iat[i, j]):,}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if 0.299 * red + 0.587 * green + 0.114 * blue < 0.55 else "#222222")
    ax.set_xticks(range(table.shape[1]), table.columns.astype(str))
    ax.set_yticks(range(table.shape[0]), table.index.astype(str))
    ax.set_xlabel(table.columns.name or "")
    ax.set_ylabel(table.index.name or "")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    return image
