import argparse

import matplotlib.pyplot as plt

from customer_intelligence import config
from customer_intelligence.charts.campaign import campaign_comparison, kpi_tiles, priority_overview, risk_value_matrix
from customer_intelligence.charts.data import load
from customer_intelligence.charts.personas import (
    balance_tier_value, churn_distribution, churn_drivers, persona_priority, persona_shares)
from customer_intelligence.charts.segments import (
    behaviour_distributions, behaviour_zscore, pca_scatter, persona_naming_rule, profile_bars, segment_size)

ALL_FIGURES = [
    segment_size, behaviour_zscore, persona_naming_rule, behaviour_distributions,
    profile_bars, pca_scatter, kpi_tiles, priority_overview, campaign_comparison,
    persona_shares, churn_distribution, risk_value_matrix, persona_priority,
    balance_tier_value, churn_drivers,
]


def save_all(source: str = config.DEFAULT_SOURCE) -> list:
    d = load(source)
    out = config.FIGURES_DIR / source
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=sorted(config.SOURCES), default=config.DEFAULT_SOURCE)
    paths = save_all(parser.parse_args().data)
    print(f"Saved {len(paths)} figures to {paths[0].parent}")


if __name__ == "__main__":
    main()
