from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from xgboost import XGBClassifier


def models():
    return {'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=2),
            'XGBoost': XGBClassifier(n_estimators=180, max_depth=4, learning_rate=.05, random_state=42, n_jobs=2, eval_metric='logloss')}


def train_selected(model, X_train, y_train, sample_weights):
    # Feature selection chỉ fit trên training set
    selector = SelectFromModel(model, threshold='median', prefit=True)

    selected_model = clone(model)
    selected_model.fit(selector.transform(X_train), y_train, sample_weight=sample_weights)

    return selected_model, selector
