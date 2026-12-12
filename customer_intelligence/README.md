# Integrated Customer Intelligence

**Owner:** Quang

- Define business KPIs: churn rate, CLV and retention cost.
- Analyze customer segments and assign meaningful persona names.
- Combine churn probability, customer segments and CLV.
- Identify high-priority customers.
- Recommend targeted retention strategies for each segment.

**Output:** Customer intelligence dataset, segment profiles and business recommendations.

## How to run

```bash
python -m src.customer_intelligence.pipeline                   # final_data/customer_master_merged.csv -> report.md
python -m src.customer_intelligence.pipeline --data synthetic  # processed/customer_master_clean.csv -> report_synthetic.md
```

Segments and churn probabilities come from the Model team's code (`models/clustering`, `models/classification`), imported
by `src/customer_intelligence/models_bridge.py`; the clustering configuration is the one
selected in `models/results.json`. The `churn` label is used only to train the model and
is dropped before any analysis.

## EDA charts

```bash
python -m src.customer_intelligence.visualize                   # -> customer_intelligence/result/merged/
python -m src.customer_intelligence.visualize --data synthetic  # -> customer_intelligence/result/synthetic/
```

`eda_customer_intelligence.ipynb` walks through the charts question by question: what the
behavioural segments are, why the personas are named as they are, the KPIs, persona × KPI,
and churn factors outside the segments. Set `SOURCE` in its first code cell.
