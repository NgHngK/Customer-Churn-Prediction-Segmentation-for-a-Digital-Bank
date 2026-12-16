import contextlib
import copy
import numpy as np
import pandas as pd
from models.classification.evaluation import evaluate as evaluate_classifier
from src.customer_intelligence import config
from src.customer_intelligence.clv import add_clv
from src.customer_intelligence.kpi import add_retention_economics
from src.customer_intelligence.prioritization import add_priority, flag_high_priority

OUT = config.OUTPUT_ROOT / "robustness"
SHARES = (0.05, 0.10, 0.20, 0.30)
N_BOOT = 1000


def load(source: str) -> pd.DataFrame:
    src = config.SOURCES[source]
    df = pd.read_csv(src["dataset"])
    label = pd.read_csv(src["input"], usecols=["customer_id", "churn"])
    df = df.merge(label, on="customer_id", validate="one_to_one")
    df.attrs["periods_per_year"] = src["periods_per_year"]
    return df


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
    out = add_clv(df, df.attrs["periods_per_year"])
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


def unseen(df: pd.DataFrame) -> pd.DataFrame:
    """Test customers only: the classifier was trained on the others."""
    return df[df["split"] == "test"].reset_index(drop=True)


class SavedScores:
    """Lets models/classification/evaluation.py score the saved model output."""
    def predict(self, scores):
        return (scores > 0.5).astype(int)

    def predict_proba(self, scores):
        return np.column_stack([1 - scores, scores])


def rankings(df: pd.DataFrame) -> dict:
    """Score per strategy (higher = contacted first)."""
    riskiest = df.groupby("persona")["churn_probability"].mean().idxmax()
    noise = np.random.default_rng(config.RANDOM_STATE).random(len(df))
    return {
        "Churn x CLV": df["expected_value_loss"].to_numpy(),
        "Churn only": df["churn_probability"].to_numpy(),
        "CLV only": df["clv_potential"].to_numpy(),
        "Segment only": (df["persona"] == riskiest).to_numpy() + noise,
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


def run(source: str) -> None:
    df = load(source)
    out = OUT / source
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n===== {source} =====")
    for name, table in (("sensitivity", sensitivity(df)), ("targeting", targeting(unseen(df)))):
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    test = unseen(df)
    metrics = evaluate_classifier(SavedScores(), test["churn_score"].to_numpy(), test["churn"])
    print("\nClassifier on the test split:", {k: round(v, 4) for k, v in metrics.items()})
    for name, part in (("train", df[df["split"] == "train"]), ("test", test)):
        hp = part["is_high_priority"]
        value = part["churn"] * part["clv_potential"]
        print(f"{name}: mean score {part['churn_score'].mean():.1%}, mean probability {part['churn_probability'].mean():.1%}, "
              f"observed churn {part['churn'].mean():.1%} | high priority: {hp.sum()} customers, "
              f"predicted {part.loc[hp, 'churn_probability'].mean():.1%}, observed {part.loc[hp, 'churn'].mean():.1%}, "
              f"others {part.loc[~hp, 'churn'].mean():.1%}, value captured {value[hp].sum() / value.sum():.1%}")
    hp = df[df["is_high_priority"]]
    print(f"Break-even save-rate multiplier: {hp['retention_cost'].sum() / hp['expected_value_saved'].sum():.3f}")


def main() -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    for source in config.SOURCES:
        run(source)


if __name__ == "__main__":
    main()
