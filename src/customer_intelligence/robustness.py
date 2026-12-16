import contextlib
import copy
import numpy as np
import pandas as pd
from src.customer_intelligence import config
from src.customer_intelligence.clv import add_clv
from src.customer_intelligence.kpi import add_retention_economics
from src.customer_intelligence.prioritization import add_priority, flag_high_priority

OUT = config.OUTPUT_ROOT / "robustness"
SHARES = (0.05, 0.10, 0.20, 0.30)
N_BOOT = 1000


def load() -> pd.DataFrame:
    src = config.SOURCES[config.DEFAULT_SOURCE]
    df = pd.read_csv(src["dataset"])
    label = pd.read_csv(src["input"], usecols=["customer_id", "churn"])
    return df.merge(label, on="customer_id", validate="one_to_one")


@contextlib.contextmanager
def override(**values):
    old = {k: getattr(config, k) for k in values}
    try:
        for k, v in values.items():
            setattr(config, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def scale_actions(save: float = 1.0, cost: float = 1.0) -> dict:
    actions = copy.deepcopy(config.RETENTION_ACTIONS)
    for a in actions.values():
        a["save_rate"] *= save
        for k in ("contact", "share", "lo", "hi"):
            a[k] *= cost
    return actions


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    out = add_clv(df, config.SOURCES[config.DEFAULT_SOURCE]["periods_per_year"])
    return flag_high_priority(add_retention_economics(add_priority(out)))


def scenarios() -> list:
    return [
        ("Save rates", "x0.5", "x1.5", dict(RETENTION_ACTIONS=scale_actions(save=0.5)), dict(RETENTION_ACTIONS=scale_actions(save=1.5))),
        ("Contact and incentive cost", "x1.5", "x0.5", dict(RETENTION_ACTIONS=scale_actions(cost=1.5)), dict(RETENTION_ACTIONS=scale_actions(cost=0.5))),
        ("Net interest margin", "1.0%", "2.0%", dict(NET_INTEREST_MARGIN=0.010), dict(NET_INTEREST_MARGIN=0.020)),
        ("Healthy annual retention", "75%", "95%", dict(BASELINE_ANNUAL_RETENTION=0.75), dict(BASELINE_ANNUAL_RETENTION=0.95)),
        ("CLV horizon", "3 years", "7 years", dict(CLV_HORIZON_YEARS=3), dict(CLV_HORIZON_YEARS=7)),
        ("Discount rate", "15%", "5%", dict(DISCOUNT_RATE=0.15), dict(DISCOUNT_RATE=0.05)),
        ("High-risk threshold", "0.30", "0.40", dict(HIGH_RISK_THRESHOLD=0.30), dict(HIGH_RISK_THRESHOLD=0.40)),
    ]


def sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    base = evaluate(df)
    base_ids = set(base.loc[base["is_high_priority"], "customer_id"])
    base_top = set(base.nsmallest(500, "priority_rank")["customer_id"])

    def row(name, side, value, res):
        hp = res[res["is_high_priority"]]
        cost, saved = hp["retention_cost"].sum(), hp["expected_value_saved"].sum()
        return dict(assumption=name, side=side, value=value, high_priority=len(hp), cost=cost,
                    value_saved=saved, roi=saved / cost - 1,
                    base_list_kept=len(base_ids & set(hp["customer_id"])) / len(base_ids),
                    top500_kept=len(base_top & set(hp.nsmallest(500, "priority_rank")["customer_id"])) / 500)

    rows = [row("Baseline", "base", "", base)]
    for name, lo, hi, lo_cfg, hi_cfg in scenarios():
        for side, value, cfg in (("low", lo, lo_cfg), ("high", hi, hi_cfg)):
            with override(**cfg):
                rows.append(row(name, side, value, evaluate(df)))
    return pd.DataFrame(rows)


def rankings(df: pd.DataFrame) -> dict:
    """Score per strategy (higher = contacted first)."""
    noise = np.random.default_rng(config.RANDOM_STATE).random(len(df))
    return {
        "Churn x CLV": df["expected_value_loss"].to_numpy(),
        "Churn only": df["churn_probability"].to_numpy(),
        "CLV only": df["clv_potential"].to_numpy(),
        "Segment only": (df["persona"] == "Dormant Customers").to_numpy() + noise,
    }


def captured(score, value, share) -> float:
    top = np.argsort(-score, kind="stable")[: int(round(share * len(score)))]
    return value[top].sum() / value.sum()


def targeting(df: pd.DataFrame) -> pd.DataFrame:
    """Share of observed churners' potential CLV captured in the top x%, with bootstrap 95% CI."""
    value = (df["churn"] * df["clv_potential"]).to_numpy()
    scores = rankings(df)
    rng = np.random.default_rng(config.RANDOM_STATE)
    boots = [rng.integers(0, len(df), len(df)) for _ in range(N_BOOT)]
    rows = []
    for share in SHARES:
        draws = {n: np.array([captured(s[b], value[b], share) for b in boots]) for n, s in scores.items()}
        for name, s in scores.items():
            lo, hi = np.percentile(draws[name], [2.5, 97.5])
            dlo, dhi = np.percentile(draws["Churn x CLV"] - draws[name], [2.5, 97.5])
            rows.append(dict(share=share, strategy=name, captured=captured(s, value, share), lo=lo, hi=hi,
                             gain_lo=dlo, gain_hi=dhi))
    return pd.DataFrame(rows)


def main() -> None:
    df = load()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    for name, table in (("sensitivity", sensitivity(df)), ("targeting", targeting(df))):
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    hp = df[df["is_high_priority"]]
    print(f"\nBreak-even save-rate multiplier: {hp['retention_cost'].sum() / hp['expected_value_saved'].sum():.3f}")
    print(f"High-priority list: {len(hp) / len(df):.1%} of customers, observed churn {hp['churn'].mean():.1%}, "
          f"rest {df.loc[~df['is_high_priority'], 'churn'].mean():.1%}, "
          f"churners captured {hp['churn'].sum() / df['churn'].sum():.1%}, value captured "
          f"{(hp['churn'] * hp['clv_potential']).sum() / (df['churn'] * df['clv_potential']).sum():.1%}")


if __name__ == "__main__":
    main()
