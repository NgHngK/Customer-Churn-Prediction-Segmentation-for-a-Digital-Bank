# Deployment and Monitoring

This part of the project serves the selected churn and segmentation models to bank staff. A FastAPI service scores customers. A Streamlit app uses this service so staff can look up a customer, see the risk of the whole portfolio and score a CSV file of customers. Each customer also gets the results of the Customer Intelligence module, for example the customer value, the retention priority and the recommended action. The monitoring part checks data drift and model performance every month and decides when the model should be retrained.

The app is at https://churn-retention-desk.streamlit.app and the API is at https://churn-retention-api-zmbg.onrender.com. The API documentation is at `/docs`.

## Overview

The API uses the two models chosen by the model team and does not train them again. The churn model is XGBoost with 38 filtered features. It has a test ROC-AUC of 0.891, PR-AUC of 0.764 and recall of 0.794. The segmentation model is K-Means with K = 4 on 13 behavior features. Input data goes through `models/inference.py`, which is the same preprocessing the model team used. The engineered features are rebuilt from the raw fields with the same formulas and rounding as the data pipeline. Because of this, the deployed scores are the same as the scores of the saved model for all 10,000 customers.

| Folder | Content |
| --- | --- |
| `api/` | FastAPI service and prediction log |
| `dashboard/` | Streamlit app for bank staff |
| `monitoring/` | Drift and performance checks, retraining thresholds |
| `core/` | Model loading, feature building and Customer Intelligence rules |
| `docker/` | Docker images for the API and the dashboard |
| `tests/` | API and monitoring tests |

## How to run

Install the dependencies from the project root.

```bash
python -m pip install -r deployment/requirements.txt -r deployment/dashboard/requirements.txt
```

On Windows, with the packages installed in `.venv`, `.\run` in the project root starts the API and the dashboard together and opens the browser. The steps below start them one by one.

Build the monitoring reports and start the API from the `deployment` folder.

```bash
cd deployment
python -m monitoring.run_monitoring
uvicorn api.main:app --port 8000
```

Start the dashboard in another terminal. It connects to `http://localhost:8000` unless `API_URL` is set.

```bash
cd deployment/dashboard
streamlit run app.py
```

The dashboard has seven pages. Each filter and customer has its own link, so a page can be shared or bookmarked.

| Page | Use |
| --- | --- |
| Overview | Recommended campaign, value at risk, the four retention priorities and the strategy for each segment |
| Campaign & strategy | Campaign cost and return, who to contact first, full strategy for each segment |
| Worklist | Filtered list of customers to contact. A click on a row opens the customer |
| Customer profile | Recommended action, reasons for the score, customer details and a what-if test |
| Score a file | Upload a CSV and download the scored customers |
| Monitoring | Model status, drift and performance by month, live drift check |
| About the model | Test metrics, rules and data notes |

The page files are in `views/`. Shared colors, labels, components and charts are in `ui/`, and `api_client.py` makes all calls to the API. If the API is asleep, the dashboard shows a progress bar and continues when the API is ready.

The tests run from the `deployment` folder with `python -m pytest tests -q`. The API can also run in Docker. The image is built from the project root.

```bash
docker build -f deployment/docker/api.Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

## Cloud deployment

Both services run on free plans. The API is a Render web service built from `deployment/docker/api.Dockerfile`, with the project root as the build context and `/health` as the health check. The image only contains the files that the API needs, and the monitoring reports are built when the image is built. It uses about 320 MB of the 512 MB memory limit. A free Render service sleeps after 15 minutes without requests, so the first request after that takes about a minute.

The dashboard runs on Streamlit Community Cloud with `deployment/dashboard/app.py` as the main file and Python 3.11. The API address is saved in the app secrets as `API_URL`. Python 3.11 is needed because the numpy version used here has no prebuilt package for newer Python versions.

## API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Service status |
| GET | `/model/info` | Model details, test metrics, risk tiers and priority actions |
| POST | `/predict` | Score one customer and show the five main risk drivers |
| POST | `/predict/batch` | Score up to 1,000 customers |
| GET | `/customers` | List customers by risk tier, priority, segment or country |
| GET | `/customers/{id}` | Look up one customer |
| GET | `/portfolio/summary` | Risk and priority mix, campaign results, segments and strategies |
| GET | `/sample-input` | Example customers in the input format |
| GET | `/monitoring/summary` | Status of each monitored month |
| GET | `/monitoring/reports/{month}` | Evidently report for one month |
| GET | `/monitoring/live` | Drift of recent requests |
| GET | `/monitoring/requests` | Prediction log |

Before scoring, the API checks the input. Categories must be valid and values must be in range. Mobile, ATM and branch transactions must add up to the total, and open complaints cannot be more than all complaints.

The churn model was trained with balanced class weights. Because of this, its raw score is higher than the real churn rate, with a mean of 0.34 while the churn rate is 0.20. The API converts the score back to the training churn rate of 20.4% in the same way as the Customer Intelligence module and returns it as `churn_probability`. Risk tiers are based on this probability. A customer is High risk from 0.35 and Medium risk from 0.15. The model test metrics and the monitoring still use the raw score with a threshold of 0.5.

## Customer Intelligence

The rules for customer value and retention priority come from `customer_intelligence`. `core/intelligence.py` imports these rules instead of copying them. This way the API gives the same CLV, risk tier, value tier, priority (P1 to P4) and recommended action as that module. The module saves results only for the 10,000 existing customers. The API applies the same rules when it scores, so new customers, uploaded files and what-if scenarios also get a priority and an action. One of the tests checks that the API matches the module output for all 10,000 customers.

## Monitoring

The reference data is the 8,000 customers in the training split. There is no data after 2025, so six months of 2026 were created from the 2,000 test customers. Each month follows one business scenario.

| Month | Scenario | Status |
| --- | --- | --- |
| 2026-01 | Normal month | OK |
| 2026-02 | Activity 5% lower after the holidays | OK |
| 2026-03 | A competitor launches a new app, logins drop 25% and 15% of customers stop transacting | WARNING |
| 2026-04 | A payment outage triples failed transactions and complaints rise | WARNING |
| 2026-05 | A deposit rate war makes large-balance customers leave while their activity looks normal | RETRAIN |
| 2026-06 | The app launch and the rate war happen in the same month | RETRAIN |

May is the most interesting month. The inputs hardly change and no drift is found, but ROC-AUC drops from 0.891 to 0.796 and recall drops to 0.606. A drift check alone would not catch this, so model performance is checked as well.

The thresholds are stored in `monitoring/thresholds.json`.

| Check | Warning | Retrain |
| --- | --- | --- |
| Feature drift | PSI ≥ 0.2 on 10% of features | PSI ≥ 0.2 on 30% of features |
| Key feature drift | One of the 10 most important features drifts | |
| Score drift | PSI ≥ 0.10 | PSI ≥ 0.25 |
| ROC-AUC | 0.03 below baseline | 0.05 below baseline |
| PR-AUC | | 0.08 below baseline |
| Recall | | Below 0.70 |
| Missing values | Rate up 10 points | |

PSI is not reliable on small samples and gives false alarms. For batches with fewer than 500 rows, the monitoring uses KS and chi-square tests with p < 0.05 instead. In tests with 60 unchanged customers it never returned RETRAIN. `avg_pending_days` is empty for 94% of customers, so it is only checked by its missing rate. Live requests do not have churn labels yet, so only drift is checked for them. When retraining is needed, the new model only replaces the current one if it performs better on the same test set.

`python -m monitoring.run_monitoring` saves `summary.json` and one HTML report per month in `monitoring/reports/`. The HTML reports are about 6 MB each and are not committed.

## Limitations

The behavior data and the 2026 months are simulated, so the results describe the simulation and not real customers. The four segments overlap (silhouette 0.15), so customers near a border could belong to either group. CLV, retention costs and save rates are based on business assumptions. The prediction log is a SQLite file inside the container and is deleted when the free service restarts.
