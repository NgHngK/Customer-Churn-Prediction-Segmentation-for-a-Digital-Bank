# Deployment and Monitoring

**Owner:** Phong

The trained models are served by a FastAPI service and used through a Streamlit tool for bank staff. A monitoring module checks data drift, prediction drift and model performance, and decides when the model should be retrained.

## Overview

| Part | Folder | Purpose |
| --- | --- | --- |
| API | `api/` | Scores churn risk, assigns a segment, explains the score and logs every prediction |
| Dashboard | `dashboard/` | Customer lookup, risk portfolio, batch scoring, model monitoring and model information |
| Monitoring | `monitoring/` | Evidently drift and performance reports with retraining triggers |
| Shared code | `core/` | Loads the saved models and builds the model features |

The API loads the two models selected by the model team without changes:

- **Churn:** XGBoost on the 38 filtered features (`models/classification/best_model.joblib`), test ROC-AUC 0.888, PR-AUC 0.764, recall 0.791.
- **Segments:** K-Means with k = 2 on 20 features (`models/clustering/best_model.joblib`).

Preprocessing is done by `models/inference.py`, the code used to evaluate the checkpoints. The API recomputes the engineered features from raw fields with the same formulas and rounding as the data pipeline. The deployed scores match the saved model exactly on all 10,000 customers.

## How to run locally

From the project root:

```bash
python -m pip install -r deployment/requirements.txt -r deployment/dashboard/requirements.txt
cd deployment
python -m monitoring.run_monitoring        # builds monitoring/reports (about 20 seconds)
uvicorn api.main:app --port 8000           # API docs at http://localhost:8000/docs
```

In a second terminal:

```bash
cd deployment/dashboard
streamlit run app.py                       # uses API_URL, default http://localhost:8000
```

Run the tests from `deployment/` with `python -m pytest tests -q`.

## Cloud deployment

| Service | Platform | Settings |
| --- | --- | --- |
| API | Render, free web service | Docker, Dockerfile `deployment/docker/api.Dockerfile`, build context: project root, health check `/health` |
| Dashboard | Streamlit Community Cloud | Main file `deployment/dashboard/app.py`; secret `API_URL` set to the API address |

The API image copies only what it needs (deployment code, `models/inference.py`, the two selected checkpoints and `data/final/final_features.csv`) and builds the monitoring reports during the build. Under a 512 MB memory limit, as on the Render free plan, it used about 320 MB after lookups, batch scoring of 300 customers and a live drift report.

Free Render services sleep after 15 minutes without traffic; the first request then takes about a minute. Open the dashboard a few minutes before a demo. `docker/dashboard.Dockerfile` runs the dashboard in a container instead, for example on a second Render service.

To build and run the API image locally from the project root:

```bash
docker build -f deployment/docker/api.Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

## API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Service status and model version |
| GET | `/model/info` | Model type, inputs, test metrics and risk tier rules |
| POST | `/predict` | Score one customer, with the five main score drivers (SHAP) |
| POST | `/predict/batch` | Score up to 1,000 customers |
| GET | `/customers` | Customers sorted by risk, filtered by tier, segment or country |
| GET | `/customers/{id}` | Look up and score one customer of the bank |
| GET | `/portfolio/summary` | Risk tiers by segment and country, segment profiles |
| GET | `/sample-input` | Customers in the input format, used as a CSV template |
| GET | `/monitoring/summary` | Drift, performance and status of each monitored month |
| GET | `/monitoring/reports/{month}` | Evidently HTML report for a month |
| GET | `/monitoring/live` | Drift of recent API requests against the training data |
| GET | `/monitoring/requests` | Prediction log statistics |

Inputs are validated before scoring: allowed categories, value ranges, channel transactions that add up to the total and open complaints that do not exceed all complaints. Optional fields such as complaint satisfaction may be empty, as in the training data.

**Risk tiers.** The classifier was trained with balanced class weights, so its score ranks customers but is higher than the real churn probability (mean 0.34 against a churn rate of 0.20). Tiers use the model decision threshold: High from 0.50, Medium from 0.25, Low below 0.25. The API also returns the customer's percentile in the customer base.

## Monitoring

The reference data is the 8,000 training customers scored by the deployed model. There is no real data after the 2025 snapshot, so six months of 2026 are simulated from the 2,000 test customers. Each month applies one business scenario. The scenarios are team assumptions used to test the monitoring, not forecasts.

| Month | Scenario | Change | Status |
| --- | --- | --- | --- |
| 2026-01 | Baseline | None | OK |
| 2026-02 | Seasonal dip | Activity and logins 5% lower | OK |
| 2026-03 | Competitor app launch | Logins 25% lower, 15% of customers stop transacting | WARNING |
| 2026-04 | App outage | Failed transactions tripled, complaint spike | WARNING |
| 2026-05 | Deposit rate war | Large-balance customers leave; features barely change | RETRAIN |
| 2026-06 | Launch and rate war | Both changes | RETRAIN |

May shows why performance must be monitored as well as drift: no feature drifts, but ROC-AUC falls from 0.888 to 0.798 and recall to 0.596.

### Retraining triggers

Thresholds are in `monitoring/thresholds.json`.

| Check | Warning | Retrain |
| --- | --- | --- |
| Feature drift (PSI per feature) | PSI ≥ 0.2 on 10% of features | PSI ≥ 0.2 on 30% of features |
| Key feature drift | Any of the 10 most important features drifts | — |
| Prediction drift (PSI of the score) | ≥ 0.10 | ≥ 0.25 |
| ROC-AUC | 0.03 below baseline | 0.05 below baseline |
| PR-AUC | — | 0.08 below baseline |
| Recall | — | Below 0.70 |
| Missing values | Rate rises by 10 points | — |

Design decisions:

- **PSI** is used for batches of at least 500 rows. On smaller samples, such as a few live requests, PSI gives false alarms, so KS tests (numbers) and chi-square tests (categories) at p < 0.05 are used instead. A single key feature then needs a Bonferroni-adjusted p-value, and a rise in missing values must exceed three standard errors. With 60 unchanged customers, no check returns RETRAIN.
- `avg_pending_days` is empty for 94% of customers, which makes PSI unstable. It is monitored by missing rate only.
- Performance checks need labels, which arrive after the quarter ends. Live requests are therefore checked for drift only.
- RETRAIN means: retrain on recent labeled data, compare with the current model on the same test set, and replace it only if it is better.

`python -m monitoring.run_monitoring` writes one Evidently report per month and `summary.json` to `monitoring/reports/`. The HTML reports are about 6 MB each and are not committed.

## Customer Intelligence

When `data/final/customer_intelligence.csv` exists (path set by `INTELLIGENCE_PATH`), the API adds customer value, priority and recommended actions to the lookup and portfolio, and uses its persona names for the segments. Until then the segments have descriptive names and the lookup shows a next step based on the risk tier.

## Limitations

- Customer behavior is simulated, so the scores and monitoring results describe that simulation, not real bank customers.
- The segmentation has two groups of very different size (538 and 9,462 customers).
- The prediction log uses SQLite inside the container and is cleared when a free-tier service restarts. A hosted database would keep it.
- Monitoring months are simulated; in production they would come from the logged requests and the churn labels observed later.
