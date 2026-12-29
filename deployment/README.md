# Deployment and monitoring

The application provides churn risk, customer segments, CLV, retention priorities and recommended actions through a FastAPI service and a Streamlit dashboard. The API loads the saved XGBoost and K-Means checkpoints and uses the same fitted preprocessing and business rules as the analysis. The two services are separate so individual requests and CSV uploads use the same scoring code.

- [Live dashboard](https://churn-retention-desk.streamlit.app)
- [API documentation](https://churn-retention-api-zmbg.onrender.com/docs)

## System structure

| Directory | Role |
| --- | --- |
| `api/` | FastAPI routes, request validation and SQLite request log |
| `core/` | Feature construction, model inference and customer value rules |
| `dashboard/` | Streamlit pages and API client |
| `monitoring/` | Evidently drift checks, performance checks and simulation |
| `docker/` | Docker build files |
| `tests/` | API and service tests |

The API accepts 33 raw input fields and builds the model predictors from them. It checks allowed ranges and selected consistency rules. Missing values with no business meaning, such as satisfaction for an unresolved complaint, can remain empty. It returns the raw churn score, binary prediction at threshold 0.5, adjusted probability, segment, value estimates and recommendation. Individual predictions can include the largest feature contributions, which explain model scores rather than causal effects.

| Endpoint | Purpose |
| --- | --- |
| `GET /health`, `GET /model/info` | Service status, model version and metrics |
| `POST /predict`, `POST /predict/batch` | Score one customer or a batch |
| `GET /sample-input` | Example records for scoring |
| `GET /customers`, `GET /customers/{customer_id}` | Filtered customer list and individual profile |
| `GET /portfolio/summary` | Portfolio and segment summaries |
| `GET /monitoring/summary`, `GET /monitoring/reports/{batch}` | Simulation results and detailed reports |
| `GET /monitoring/live`, `GET /monitoring/requests` | Recent requests and live monitoring |

The dashboard has seven pages: Overview, Campaign & strategy, Worklist, Customer profile, Score a file, Monitoring and About the model. Users can review the whole portfolio, inspect individual customers, test changes to inputs or score a CSV of up to 5,000 customers.

## Deployment validation

The final report records 12 automated tests covering scoring, validation, logging, recommendations and monitoring. The service reproduces the original analysis outputs for all 10,000 customers; API scores on a sample of 20 customers match the saved model within 0.0001. These checks validate the deployment implementation, not performance at a real bank.

## Monitoring method

The reference distribution uses the 8,000 training customers. For batches of at least 500 records, the monitor uses Population Stability Index (PSI). An input is flagged at PSI >= 0.20. The monitor checks 38 inputs for distribution drift (37 classification features and one additional clustering feature). Average pending days has too few non-missing values for PSI and is checked through its missing rate instead. Smaller batches use statistical tests for numerical and categorical features.

| Check | Warning | Retraining review |
| --- | ---: | ---: |
| Share of flagged inputs | >= 10% | >= 30% |
| Raw churn score PSI | >= 0.10 | >= 0.25 |
| ROC-AUC drop | >= 0.03 | >= 0.05 |
| AP drop | — | >= 0.08 |
| Recall | — | < 0.70 |

A shift in a key feature or a sufficiently large increase in missing values can also trigger a warning. The full settings are in [thresholds.json](monitoring/thresholds.json). Performance checks require observed churn labels. With a 12-month horizon, real outcomes can arrive much later than input drift alerts.

## Monitoring results

Six simulated months use 1,000 observations sampled with replacement from the 2,000 test customers. The scenarios test monitoring behavior; they are not independent monthly cohorts or forecasts. AP is average precision.

| Month | Scenario | Status | Input drift | Score PSI | ROC-AUC | AP | Precision | Recall | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Test baseline | — | — | — | — | 0.891 | 0.764 | 0.576 | 0.794 | 0.667 |
| Jan | Unchanged | OK | 0.0% | 0.020 | 0.907 | 0.787 | 0.560 | 0.806 | 0.661 |
| Feb | Mild slowdown | OK | 0.0% | 0.022 | 0.894 | 0.743 | 0.519 | 0.790 | 0.626 |
| Mar | Rival app | Warning | 13.2% | 0.046 | 0.905 | 0.791 | 0.566 | 0.834 | 0.674 |
| Apr | Payment outage | Warning | 10.5% | 0.160 | 0.856 | 0.712 | 0.463 | 0.825 | 0.593 |
| May | Deposit rate shock | Retrain | 0.0% | 0.015 | 0.796 | 0.685 | 0.642 | 0.606 | 0.624 |
| Jun | App and rates | Retrain | 10.5% | 0.025 | 0.798 | 0.640 | 0.543 | 0.577 | 0.560 |

In March, input drift increases but ranking performance remains stable. In April, a payment outage increases the number of customers flagged as likely to leave. In May, the relationship between customer inputs and churn changes while input drift remains below the alert limits. ROC-AUC falls from 0.891 to 0.796 and recall falls to 0.606. Drift checks alone would miss this problem.

A Retrain status starts a manual review. It does not retrain or replace the model automatically. The proposed policy is to check data quality and temporary events, train a candidate using recent labeled customers, compare it on a later independent cohort and retain the previous model for rollback. The policy has not been tested with real outcomes.

## How to run locally

Install the root `requirements.txt` in a Python 3.11 environment as described in the [main README](../README.md). Run `python run.py` from the project root to start both services, or start them in separate terminals as follows. Activate the same environment in each terminal.

API (from the project root):

```bash
cd deployment
python -m uvicorn api.main:app --port 8000
```

Check http://127.0.0.1:8000/health. The model version defaults to `xgboost-filtered-38-tuned_kmeans-k4`. Interactive endpoint documentation is at http://127.0.0.1:8000/docs.

Dashboard (from the project root, in a second terminal):

```bash
cd deployment/dashboard
python -m streamlit run app.py
```

Open http://127.0.0.1:8501. The API URL defaults to `http://127.0.0.1:8000`. Set `API_URL` in the environment or Streamlit secrets if the API runs elsewhere.

## Monitoring and tests

From the project root, in an activated environment:

```bash
cd deployment
python -m monitoring.run_monitoring
python -m pytest tests -q
```

The monitor writes `monitoring/reports/summary.json` and HTML reports. The API starts generating missing reports on startup. Live requests are logged in SQLite in the runtime directory.

## Docker and online deployment

Build and start the API from the project root:

```bash
docker build -f deployment/docker/api.Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

| Service | Platform | Settings |
| --- | --- | --- |
| API | Render web service (Docker) | Dockerfile: `deployment/docker/api.Dockerfile`; build context: project root; health check: `/health` |
| Dashboard | Streamlit Community Cloud | Main file: `deployment/dashboard/app.py`; Python 3.11; secret: `API_URL = "https://<your-api-address>"` |

Deploy the API first. The dashboard uses its public address. Remote services may need time to start after inactivity. The application is a research prototype, not a production banking system. It requires independent validation, privacy and security review, and real campaign and monitoring data before operational use.

See Sections 7 and 8 and Appendix C of the [final report](../docs/Business%20Analytics-1.pdf).
