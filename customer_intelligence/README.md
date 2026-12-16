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
python -m src.customer_intelligence.pipeline    # data/final/final_features.csv -> dataset and tables
python -m src.customer_intelligence.visualize   # -> customer_intelligence/result/merged/

# LaTeX section (customer_intelligence/latex/customer_intelligence.tex)
python -m src.customer_intelligence.robustness      # sensitivity and targeting comparison
python -m src.customer_intelligence.report_figures  # -> customer_intelligence/latex/figures/
```

Results are written up in [report.md](report.md). [report_synthetic.md](report_synthetic.md) and
`result/synthetic/` are archived results on an earlier dataset and can no longer be re-run.

Segments and churn probabilities come from the Model team's code (`models/clustering`,
`models/classification`), imported by `src/customer_intelligence/models_bridge.py`. The
configurations are the ones selected in `results_clustering.json` and
`results_classification.json`. The `churn` label is used only to train the classifier and
is dropped before any analysis.

`eda_customer_intelligence.ipynb` walks through the charts question by question: what the
segments are, why the personas are named as they are, the KPIs, persona × KPI, and the
churn factors within each segment.
