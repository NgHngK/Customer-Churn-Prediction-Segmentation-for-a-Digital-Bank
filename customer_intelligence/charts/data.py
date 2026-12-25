from dataclasses import dataclass

import numpy as np
import pandas as pd

from customer_intelligence import config
from customer_intelligence.charts.style import PERSONA_COLORS, PRIORITIES
from customer_intelligence.inputs import models_bridge
from customer_intelligence.inputs.customers import add_model_features


@dataclass
class CIData:
    source: str
    df: pd.DataFrame
    kpis: pd.DataFrame
    priority: pd.DataFrame
    profiles: pd.DataFrame
    features: pd.DataFrame
    processed: np.ndarray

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
            f"`python -m customer_intelligence.pipeline --data {source}` first")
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
