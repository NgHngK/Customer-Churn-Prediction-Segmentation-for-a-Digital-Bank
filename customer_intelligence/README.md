# Integrated Customer Intelligence

**Owner:** Quang

- Define business KPIs: churn rate, CLV and retention cost.
- Analyze customer segments and assign meaningful persona names.
- Combine churn probability, customer segments and CLV.
- Identify high-priority customers.
- Recommend targeted retention strategies for each segment.

**Output:** Customer intelligence datasets, segment profiles and business recommendations.

## Reports

- [latex/customer_intelligence.tex](latex/customer_intelligence.tex): section for the project report, covering both datasets.
- [report.md](report.md): working summary of the same results.

## How to run

```bash
python -m src.customer_intelligence.pipeline                     # final dataset: data/final/final_features.csv
python -m src.customer_intelligence.pipeline --data synthetic    # data/raw_synthetic/customer_master_clean.csv
python -m src.customer_intelligence.visualize                    # -> result/merged/
python -m src.customer_intelligence.visualize --data synthetic   # -> result/synthetic/
python -m src.customer_intelligence.robustness                   # sensitivity and targeting, both datasets
python -m src.customer_intelligence.report_figures               # -> latex/figures/
```

The final dataset is called `merged` in the code. Per-customer results are written to
`data/processed/customer_intelligence_merged.csv` and `customer_intelligence_synthetic.csv`.

`models_bridge.py` imports the preprocessing and training functions from `models/clustering` and
`models/classification`, and uses the configurations selected there. The classifier is trained as in
`models/classification/main.py` (80% split, balanced class weights). `churn_score` is the raw model
output; `churn_probability` reverses the effect of the class weights, because CLV needs the real
churn level. The `churn` label is otherwise used only in `robustness.py`, on the test split.

`eda_customer_intelligence.ipynb` walks through the charts for the final dataset.
