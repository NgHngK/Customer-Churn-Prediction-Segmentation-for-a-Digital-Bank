# Deployment and Monitoring

**Owner:** Phong

We serve the selected models through a FastAPI service and a Streamlit tool for bank staff. Each score comes with the Customer Intelligence results: customer value, retention priority and a recommended action. A monitoring module checks drift and model performance and decides when the model should be retrained.

Live:

- Dashboard: https://churn-retention-desk.streamlit.app
- API: https://churn-retention-api-zmbg.onrender.com (docs at `/docs`)

## Overview

| Folder | Content |
| --- | --- |
| `api/` | FastAPI service: scoring, customer lookup, portfolio, monitoring endpoints and a prediction log |
| `dashboard/` | Streamlit app: customer lookup, risk portfolio, batch scoring, monitoring and model information |
| `monitoring/` | Evidently drift and performance reports, retraining thresholds |
| `core/` | Model loading, feature building and the Customer Intelligence rules |
| `docker/` | Images for the API and the dashboard |
| `tests/` | API and monitoring tests |

The API uses the models selected by the model team without changes: XGBoost on the 38 filtered features (test ROC-AUC 0.888, PR-AUC 0.764, recall 0.791) and K-Means with K = 2 on 20 features. Preprocessing goes through `models/inference.py`, and the engineered features are rebuilt from raw fields with the same formulas and rounding as the data pipeline. The deployed scores match the saved model on all 10,000 customers.

## How to run

From the project root:

```bash
python -m pip install -r deployment/requirements.txt -r deployment/dashboard/requirements.txt
cd deployment
python -m monitoring.run_monitoring
uvicorn api.main:app --port 8000
```

In a second terminal:

```bash
cd deployment/dashboard
streamlit run app.py
```

The dashboard reads the API address from `API_URL` (default `http://localhost:8000`). Run the tests from `deployment/` with `python -m pytest tests -q`.

To run the API in Docker, from the project root:

```bash
docker build -f deployment/docker/api.Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

## Cloud deployment

The API runs on a free Render web service built from `deployment/docker/api.Dockerfile` with the project root as build context and `/health` as health check. The image contains only the deployment code, `models/inference.py`, the two checkpoints, `data/final/final_features.csv` and `src/customer_intelligence`, and it builds the monitoring reports at build time. It uses about 320 MB of the 512 MB free-plan memory.

The dashboard runs on Streamlit Community Cloud with main file `deployment/dashboard/app.py`, Python 3.11 and the secret `API_URL`. Newer Python versions have no prebuilt wheel for the pinned numpy. A free Render service sleeps after 15 minutes without traffic, so the first request after that takes about a minute.

## API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Service status |
| GET | `/model/info` | Model details, test metrics, risk tiers and priority actions |
| POST | `/predict` | Score one customer, with the five main risk drivers |
| POST | `/predict/batch` | Score up to 1,000 customers |
| GET | `/customers` | Filter by risk tier, priority, segment or country; sort by risk, priority rank or value at risk |
| GET | `/customers/{id}` | Look up one customer |
| GET | `/portfolio/summary` | Risk and priority mix, campaign KPIs, segments and strategies |
| GET | `/sample-input` | Example customers in the input format |
| GET | `/monitoring/summary` | Status of each monitored month |
| GET | `/monitoring/reports/{month}` | Evidently report for a month |
| GET | `/monitoring/live` | Drift of recent requests |
| GET | `/monitoring/requests` | Prediction log |

Inputs are checked before scoring: categories, value ranges, channel transactions that add up to the total and open complaints that do not exceed all complaints.

The classifier was trained with balanced class weights, so its raw score is higher than the real churn rate (mean 0.34 against 0.20). We correct the score back to the training churn rate of 20.4%, as the Customer Intelligence module does, and return it as `churn_probability`. Risk tiers use that probability: High from 0.35, Medium from 0.15. The test metrics and monitoring use the raw score at 0.5.

## Customer Intelligence

`core/intelligence.py` imports the rules from `src/customer_intelligence` rather than copying them: CLV, risk and value tiers, the P1 to P4 priority matrix, retention costs and the action, offer and channel for each persona. The module itself writes results for the 10,000 known customers. The API applies the same rules at scoring time, so new customers, uploaded files and what-if scenarios also get a priority. A test checks that the API gives the same results as the module for all 10,000 customers.

## Monitoring

The reference data is the 8,000 training customers. We have no data after 2025, so we built six months of 2026 from the 2,000 test customers, each with one business scenario.

| Month | Scenario | Status |
| --- | --- | --- |
| 2026-01 | Normal month | OK |
| 2026-02 | Activity 5% lower after the holidays | OK |
| 2026-03 | Competitor app launch: logins 25% lower, 15% of customers stop transacting | WARNING |
| 2026-04 | Payment outage: failed transactions tripled, complaint spike | WARNING |
| 2026-05 | Deposit rate war: large-balance customers leave, inputs barely change | RETRAIN |
| 2026-06 | App launch and rate war together | RETRAIN |

In May no feature drifts, but ROC-AUC falls from 0.888 to 0.798 and recall to 0.596. Drift checks alone would miss this, so both are needed.

Thresholds are in `monitoring/thresholds.json`:

| Check | Warning | Retrain |
| --- | --- | --- |
| Feature drift | PSI ≥ 0.2 on 10% of features | PSI ≥ 0.2 on 30% of features |
| Key feature drift | One of the 10 most important features drifts | |
| Score drift | PSI ≥ 0.10 | PSI ≥ 0.25 |
| ROC-AUC | 0.03 below baseline | 0.05 below baseline |
| PR-AUC | | 0.08 below baseline |
| Recall | | Below 0.70 |
| Missing values | Rate up 10 points | |

PSI gives false alarms on small samples, so batches under 500 rows use KS and chi-square tests (p < 0.05) instead. On 60 unchanged customers this never returns RETRAIN. `avg_pending_days` is empty for 94% of customers and is checked by missing rate only. Live requests have no labels yet, so they are checked for drift only. After a RETRAIN, the new model replaces the current one only if it does better on the same test set.

`python -m monitoring.run_monitoring` writes `summary.json` and one HTML report per month to `monitoring/reports/`. The HTML reports (about 6 MB each) are not committed.

## Limitations

The behavior data and the 2026 months are simulated, so the results describe that simulation rather than real customers. The two segments differ a lot in size (538 and 9,462 customers). CLV, retention costs and save rates are business assumptions. The prediction log is a SQLite file inside the container and is lost when the free service restarts.
