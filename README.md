# Customer Churn Prediction and Segmentation for a Digital Bank

This project predicts which customers of a digital bank are likely to leave, groups them by behavior, and recommends whom to contact first. The results are available through an API and a dashboard for bank staff.

- Dashboard: https://churn-retention-desk.streamlit.app
- API documentation: https://churn-retention-api-zmbg.onrender.com/docs

## Quick start

**1. Get the code**

```bash
git clone https://github.com/NgHngK/Customer-Churn-Prediction-Segmentation-for-a-Digital-Bank.git
cd Customer-Churn-Prediction-Segmentation-for-a-Digital-Bank
```

**2. Install the libraries**

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**3. Start the app**

| System | Command |
| --- | --- |
| Windows | `.\run` |
| macOS or Linux | `.venv/bin/python run.py` |

This starts the API and the dashboard, then opens http://127.0.0.1:8501 in the browser. Press `Ctrl+C` to stop both.

## Project structure

| Folder | Content |
| --- | --- |
| [data](data/README.md) | Kaggle data, generated behavior and final feature table |
| [data_engineering](data_engineering/README.md) | Data generation, cleaning, feature engineering and checks |
| [eda](eda/README.md) | Exploratory analysis notebooks |
| [models](models/README.md) | Churn classification and customer segmentation |
| [customer_intelligence](customer_intelligence/README.md) | Customer value, retention priority and recommendations |
| [deployment](deployment/README.md) | API, dashboard, monitoring, Docker files and tests |
| [docs](docs/kaggle_behavior_data.md) | Data dictionary |

## Run the deployment step by step

Activate the environment in every new terminal. All commands below assume it is active.

| System | Command |
| --- | --- |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| macOS or Linux | `source .venv/bin/activate` |

### API

```bash
cd deployment
python -m uvicorn api.main:app --port 8000
```

Open http://127.0.0.1:8000/health to check that it is running. The value of `model_version` should be `xgboost-filtered-38-tuned_kmeans-k4`. All endpoints can be tried at http://127.0.0.1:8000/docs.

### Dashboard

Keep the API running and open a second terminal in the project folder:

```bash
cd deployment/dashboard
python -m streamlit run app.py
```

The dashboard uses the API at `http://localhost:8000`. To use another address, set `API_URL` before starting it:

| System | Command |
| --- | --- |
| Windows (PowerShell) | `$env:API_URL = "http://127.0.0.1:8010"` |
| macOS or Linux | `export API_URL=http://127.0.0.1:8010` |

### Monitoring

```bash
cd deployment
python -m monitoring.run_monitoring
```

This checks six simulated months and writes the reports to `deployment/monitoring/reports/`. The API creates the reports by itself if they are missing.

### Tests

```bash
cd deployment
python -m pytest tests -q
```

### Docker

Run from the project folder:

```bash
docker build -f deployment/docker/api.Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

### Deploy online

| Service | Platform | Settings |
| --- | --- | --- |
| API | Render web service (Docker) | Dockerfile: `deployment/docker/api.Dockerfile`; build context: project root; health check: `/health` |
| Dashboard | Streamlit Community Cloud | Main file: `deployment/dashboard/app.py`; Python 3.11; secret: `API_URL = "https://<your-api-address>"` |

Deploy the API first, because the dashboard needs its address.

## Reproduce the full analysis

**1. Data**

```bash
python data_engineering/generate_synthetic.py
python data_engineering/clean_and_merge.py
python data_engineering/build_features.py
python data_engineering/validate_data.py
```

**2. Exploratory analysis**

```bash
python -m jupyter lab eda
```

Notebooks `01` to `08` are independent and can be run in any order. See [eda](eda/README.md) for what each one covers.

**3. Models**

```bash
python models/clustering/main.py
python models/classification/tune.py
python models/classification/main.py
```

Saved checkpoints are reused. To train again after a change in data, code or library versions, first move the `checkpoints` folders in `models/clustering` and `models/classification` to another place.

**4. Customer intelligence**

```bash
python -m customer_intelligence.pipeline
python -m customer_intelligence.pipeline --data synthetic
python -m customer_intelligence.charts.export
python -m customer_intelligence.analysis.robustness
```