# Customer Churn Prediction and Segmentation for a Digital Bank

Customer churn is a major problem for banks. This project combines machine learning and customer value analysis to identify customers at risk of leaving, understand their banking behavior, and decide which customers to contact first. It was developed for the Introduction to Business Analytics (IT4063E) course at Hanoi University of Science and Technology.

The study uses 10,000 customers from a public Kaggle dataset. Since the original data contain no activity history, we simulate monthly transactions, app usage, cash flows, balances and complaints for 2025. The original customer profiles and churn labels remain unchanged. We assume that churn refers to the following 12 months (2026), since the source does not provide churn dates.

- [Live dashboard](https://churn-retention-desk.streamlit.app)
- [API documentation](https://churn-retention-api-zmbg.onrender.com/docs)
- [Final project report](docs/Business%20Analytics-1.pdf)

> **If the dashboard shows "This app has gone to sleep due to inactivity", this is not an error.** Free hosting puts the app to sleep when nobody has used it for a while.
>
> 1. Click **"Yes, get this app back up!"** and wait a few minutes. No account is needed.
> 2. If the dashboard opens but cannot reach the API, the API is still waking up. Open the [API status page](https://churn-retention-api-zmbg.onrender.com/health), wait about one minute until it shows `"status":"ok"`, then refresh the dashboard.

## Project workflow

Data preparation and exploratory analysis are followed by feature analysis, churn classification and customer segmentation. The selected models are used to estimate customer lifetime value (CLV), rank customers by expected loss and recommend retention actions. A FastAPI service and a Streamlit dashboard deliver the results and monitor model performance.

## Main results

| Task | Selected method | Result |
| --- | --- | --- |
| Churn prediction | XGBoost, 38 features | Test ROC-AUC 0.8906; AP 0.7642; recall 79.36%; F1 0.6674 |
| Customer segmentation | K-Means, 13 behavioral features, K = 4 | Silhouette 0.1455; mean resampling ARI 0.9713; smallest segment 5.64% |
| Customer targeting | Churn probability × potential CLV | 80.5% of churners' potential CLV captured by contacting 20% of test customers; 70.9% for risk alone |
| Retention campaign | 1,952 high-priority customers | Estimated cost €219.6k; gross value saved €1.1643M; net ROI 4.30 (430%) |
| Monitoring | Six simulated months | A deposit-rate shock lowers ROC-AUC to 0.796 despite no flagged input drift |

XGBoost outperforms an RFM-based logistic regression (ROC-AUC 0.6054) and slightly outperforms a WoE scorecard using the same 38 features (0.8792) in five-fold cross-validation. The four customer segments are stable but overlap. They are useful for describing customer behavior rather than identifying separate natural groups.

These results describe a simulation. The behavioral data were generated partly from the churn label, and campaign returns depend on assumed costs and save rates. Neither predictive performance nor the effect of retention actions has been validated with real bank data.

## Repository structure

| Module | Description |
| --- | --- |
| [data/](data/) | Original, simulated, cleaned and final datasets |
| [data_engineering/](data_engineering/README.md) | Data generation, cleaning, feature engineering, validation and data dictionary |
| [eda/](eda/README.md) | Exploratory analysis and traditional baselines |
| [models/classification/](models/classification/README.md) | Churn classification and model comparison |
| [models/clustering/](models/clustering/README.md) | Customer segmentation and cluster selection |
| [customer_intelligence/](customer_intelligence/README.md) | CLV, retention priorities and campaign analysis |
| [deployment/](deployment/README.md) | API, dashboard, tests and monitoring |
| [docs/](docs/) | Final project report |

## Quick start

Clone the repository and install the dependencies with Python 3.11.

```bash
git clone https://github.com/NgHngK/Customer-Churn-Prediction-Segmentation-for-a-Digital-Bank.git
cd Customer-Churn-Prediction-Segmentation-for-a-Digital-Bank
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.\run.bat
```

macOS or Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

The launcher starts the API and the dashboard, then opens http://127.0.0.1:8501. Press `Ctrl+C` to stop the processes started by the launcher. The saved model checkpoints and final data are already included, so retraining is not required to use the application.

See [deployment](deployment/README.md) for manual startup, Docker, online deployment, tests and monitoring.

## Reproduce the analysis

Run the following commands from the repository root after activating the environment (`.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux). In Git Bash on Windows, use `source .venv/Scripts/activate`.

```bash
python data_engineering/generate_synthetic.py
python data_engineering/clean_and_merge.py
python data_engineering/build_features.py
python data_engineering/validate_data.py
python -m jupyter lab
```

In Jupyter, run the exploratory notebooks in `eda/01_...` through `eda/07_...`, then `models/feature_analysis/analyze_features.ipynb` and the two `models/*/feature_selection.ipynb` notebooks. The feature selection notebooks create the feature lists used for training. You can skip them when using the supplied selected_features.json files. Close Jupyter or use another activated terminal for the following commands:

```bash
python models/clustering/main.py
python models/classification/tune.py
python models/classification/main.py
```

Open the two `ablation_study.ipynb` notebooks and `eda/08_traditional_baselines.ipynb` to review the model comparisons. See the inference section below. If the configuration changes, back up the existing checkpoint folders before retraining.

```bash
python -m customer_intelligence.pipeline
python -m customer_intelligence.pipeline --data synthetic
python -m customer_intelligence.charts.export
python -m customer_intelligence.analysis.robustness
```

The second command uses an earlier, fully simulated dataset that is provided for a separate method check. The main results use the Kaggle-based dataset. The [final report](docs/Business%20Analytics-1.pdf) describes the analysis, assumptions and limitations in detail.

## Inference

The selected models are already included in the repository. To make predictions using the saved checkpoints, run the following commands from the project root.

```bash
python models/inference.py --checkpoint models/classification/best_model.joblib --input data/final/final_features.csv --output predictions_churn.csv
python models/inference.py --checkpoint models/clustering/best_model.joblib --input data/final/final_features.csv --output predictions_clusters.csv
```

The classification script returns the predicted class and raw model probability. Customer Intelligence adjusts this probability for balanced class weights before calculating CLV. The clustering script assigns customers to the saved centroids.

Each checkpoint contains the trained model, feature list, fitted preprocessing and PCA when applicable. Training scripts reuse completed checkpoints when the run ID matches. Back up the existing checkpoint folders before retraining with different data, code or settings.
