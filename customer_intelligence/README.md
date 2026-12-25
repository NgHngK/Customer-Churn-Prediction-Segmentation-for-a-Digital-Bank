# Integrated Customer Intelligence

**Owner:** Quang

Combines the churn model, the customer segments and customer lifetime value (CLV) to decide which customers to retain, in what order and with which action.

## Run

From the project root:

```bash
python -m customer_intelligence.pipeline               # KPIs, segment profiles, priorities, recommendations
python -m customer_intelligence.charts.export          # PNG charts -> reports/figures/
python -m customer_intelligence.analysis.robustness    # sensitivity and targeting, both datasets
python -m customer_intelligence.charts.latex           # PDF figures -> reports/latex/figures/
```

Run the pipeline first. `charts.latex` needs the pipeline on both datasets and `analysis.robustness`. The first two commands use the final dataset; add `--data synthetic` for the other one.

| Dataset | Input | Customer-level result |
| --- | --- | --- |
| `merged` (final) | `data/final/final_features.csv` | `data/processed/customer_intelligence_merged.csv` |
| `synthetic` | `data/raw_synthetic/customer_master_clean.csv` | `data/processed/customer_intelligence_synthetic.csv` |

Summary tables are written to `outputs/`, which is not committed.

## Structure

```text
customer_intelligence/
├── config.py               paths, thresholds and business assumptions
├── pipeline.py             main entry point
├── inputs/
│   ├── customers.py        loads customers and adds segment and churn probability
│   └── models_bridge.py    runs the configurations selected in models/
├── rules/
│   ├── segments.py         persona names and segment profiles
│   ├── clv.py              annual margin and CLV
│   ├── priority.py         risk tier, value tier and priority P1 to P4
│   ├── economics.py        retention cost, value saved and KPIs
│   └── recommendation.py   action, offer and channel
├── analysis/
│   └── robustness.py       sensitivity of assumptions and targeting test
├── charts/                 chart functions, PNG export and LaTeX figures
├── notebooks/              EDA walkthrough of the final dataset
├── reports/                report.md, LaTeX section and figures
└── outputs/                generated tables
```

`rules/` depends only on `config.py`. The deployment API imports it, so scores in the app follow the same rules.

## Method notes

- The classifier is trained as in `models/classification/main.py` (80% split, balanced class weights). `churn_score` is the raw model output; `churn_probability` reverses the effect of the class weights, because CLV needs the real churn level.
- Apart from training, the `churn` label is used only in `analysis/robustness.py`, on the test split.

Reports: [summary](reports/report.md) and [LaTeX section](reports/latex/customer_intelligence.tex).
