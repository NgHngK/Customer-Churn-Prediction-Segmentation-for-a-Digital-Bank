"""Customer Intelligence (CLV, priority, retention actions) for any scored customer.

The formulas and settings come from the Customer Intelligence module in
src/customer_intelligence. They are imported, not copied, so the API gives the same
numbers as that module's output and follows any change made there. The module itself
writes results for the 10,000 known customers only; this file applies the same rules
to new customers and what-if scenarios.
"""
import sys

import numpy as np
import pandas as pd

from . import config

if str(config.PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(config.PROJECT_ROOT))

from src.customer_intelligence import config as ci_config  # noqa: E402
from src.customer_intelligence.clv import add_clv  # noqa: E402
from src.customer_intelligence.kpi import add_retention_economics, portfolio_kpis  # noqa: E402
from src.customer_intelligence.prioritization import PRIORITY_MATRIX, risk_tier  # noqa: E402
from src.customer_intelligence.recommendation import (  # noqa: E402
    PERSONA_STRATEGIES, PRIORITY_ACTIONS, add_recommended_action)
from src.customer_intelligence.segment_analysis import name_personas  # noqa: E402

# Final dataset: one churn label per year
PERIODS_PER_YEAR = ci_config.SOURCES['merged']['periods_per_year']
HIGH_RISK = ci_config.HIGH_RISK_THRESHOLD
MEDIUM_RISK = ci_config.MEDIUM_RISK_THRESHOLD
PRIORITIES = list(PRIORITY_ACTIONS)
HIGH_PRIORITY = ['P1 - Save now', 'P2 - Save efficiently']

COLUMNS = ['churn_probability', 'risk_tier', 'persona', 'annual_margin', 'clv', 'clv_potential',
           'value_tier', 'expected_value_loss', 'priority', 'retention_cost', 'assumed_save_rate',
           'expected_customers_saved', 'expected_value_saved', 'expected_net_benefit',
           'is_high_priority', 'recommended_action', 'recommended_offer', 'recommended_channel']


def to_probability(scores, train_churn_rate):
    """Undo the balanced class weights so the score matches the real churn level.

    Same formula as models_bridge.to_probability in src/customer_intelligence.
    """
    churn = np.asarray(scores, dtype=float) * train_churn_rate
    return churn / (churn + (1 - np.asarray(scores, dtype=float)) * (1 - train_churn_rate))


class Intelligence:
    """Rules fitted on the customer base: churn rate, persona names and value cutoffs."""

    def __init__(self, customers, scores, segment_ids):
        base = customers.assign(churn_score=scores, segment_id=segment_ids)
        self.train_churn_rate = float(base.loc[base['split'] == 'train', 'churn'].mean())
        self.personas = {int(k): v for k, v in name_personas(base).items()}
        clv_potential = add_clv(self._prepare(base), PERIODS_PER_YEAR)['clv_potential']
        self.high_value = float(clv_potential.quantile(ci_config.HIGH_VALUE_QUANTILE))
        self.low_value = float(clv_potential.quantile(ci_config.LOW_VALUE_QUANTILE))
        self.portfolio = self.enrich(base, scores, segment_ids)
        self.portfolio['priority_rank'] = (
            self.portfolio['expected_net_benefit'].where(self.portfolio['is_high_priority'])
            .rank(ascending=False, method='first').astype('Int64'))

    def _prepare(self, raw, scores=None, segment_ids=None):
        out = raw.copy()
        if scores is not None:
            out['churn_score'] = np.asarray(scores, dtype=float)
        if segment_ids is not None:
            out['segment_id'] = np.asarray(segment_ids)
        out['churn_probability'] = to_probability(out['churn_score'], self.train_churn_rate)
        for column in ['tx_amount_12m', 'complaints_12m']:
            out[column] = pd.to_numeric(out[column], errors='coerce').fillna(0.0)
        return out

    def value_tier(self, clv_potential):
        return pd.Series(np.select([clv_potential >= self.high_value, clv_potential >= self.low_value],
                                   ['High', 'Medium'], 'Low'), index=clv_potential.index)

    def enrich(self, raw, scores, segment_ids):
        """CLV, risk and value tiers, priority and recommended action per customer."""
        df = add_clv(self._prepare(raw, scores, segment_ids), PERIODS_PER_YEAR)
        df['persona'] = df['segment_id'].map(self.personas)
        df['risk_tier'] = risk_tier(df['churn_probability'])
        df['value_tier'] = self.value_tier(df['clv_potential'])
        df['priority'] = [PRIORITY_MATRIX.get(k, 'P4 - Low touch')
                          for k in zip(df['risk_tier'], df['value_tier'])]
        df = add_retention_economics(df)
        df['is_high_priority'] = df['priority'].isin(HIGH_PRIORITY) & (df['expected_net_benefit'] > 0)
        df = add_recommended_action(df)
        return df[COLUMNS]

    # ----------------------------------------------------------- summaries
    def kpis(self):
        df = self.portfolio
        return {'all_customers': portfolio_kpis(df),
                'high_priority_campaign': portfolio_kpis(df, df['is_high_priority'])}

    def strategies(self):
        out = []
        for segment_id, persona in sorted(self.personas.items()):
            base = persona.rstrip('0123456789 ')
            out.append({'segment_id': segment_id, 'persona': persona,
                        **PERSONA_STRATEGIES.get(base, {})})
        return out
