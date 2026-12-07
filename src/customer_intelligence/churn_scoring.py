import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.customer_intelligence import config
from src.utils import DATA_PATH

NON_FEATURES = [
    "customer_id", "full_name", "email", "account_open_date", "last_tx_date",
    "churn", "email_missing_flag",
]
CATEGORICAL = ["country", "gender", "preferred_channel"]


def _baseline_oof_probabilities(master: pd.DataFrame) -> pd.Series:
    X = master.drop(columns=NON_FEATURES)
    y = master["churn"]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        remainder="passthrough",
    )
    model = Pipeline([
        ("pre", pre),
        ("clf", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=config.RANDOM_STATE)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    return pd.Series(proba, index=master.index)


def score_churn(master: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return master + `churn_probability`, `churn_proba_source`, and scoring info."""
    df = master.copy()
    pred_path = DATA_PATH / config.CHURN_PREDICTIONS_FILE
    if pred_path.is_file():
        preds = pd.read_csv(pred_path)[["customer_id", "churn_probability"]]
        df = df.merge(preds, on="customer_id", how="left", validate="one_to_one")
        missing = int(df["churn_probability"].isna().sum())
        if missing:
            raise ValueError(f"{missing} customers have no churn_probability in {pred_path.name}")
        source = f"model predictions ({pred_path.name})"
    else:
        df["churn_probability"] = _baseline_oof_probabilities(df)
        source = "baseline HistGradientBoosting, 5-fold out-of-fold"
    df["churn_proba_source"] = source
    info = {
        "source": source,
        "auc": roc_auc_score(df["churn"], df["churn_probability"]),
    }
    return df, info
