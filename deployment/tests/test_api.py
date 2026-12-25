"""API tests. Run from the deployment folder: python -m pytest tests -q"""
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

DEPLOYMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOYMENT))
os.environ['DB_PATH'] = str(Path(tempfile.mkdtemp()) / 'test.db')

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from core import config  # noqa: E402
from core.features import INPUT_FIELDS  # noqa: E402


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope='module')
def customers():
    return pd.read_csv(config.FEATURES_PATH)


def record(row):
    data = row[['customer_id'] + INPUT_FIELDS].to_dict()
    return {k: (None if pd.isna(v) else (v.item() if hasattr(v, 'item') else v)) for k, v in data.items()}


def test_health(client):
    body = client.get('/health').json()
    assert body['status'] == 'ok'
    assert body['customers_loaded'] == 10000


def test_predict_matches_saved_model(client, customers):
    """The API must reproduce the score of the model team's checkpoint."""
    sys.path.insert(0, str(config.MODELS_DIR))
    from inference import predict as model_predict

    rows = customers.sample(20, random_state=1)
    expected = model_predict(rows, config.CLASSIFIER_PATH)['churn_probability'].to_numpy()
    for (_, row), score in zip(rows.iterrows(), expected):
        body = client.post('/predict', json=record(row)).json()
        assert abs(body['churn_score'] - score) < 1e-4
        assert body['risk_tier'] in {'High', 'Medium', 'Low'}
        assert len(body['top_factors']) == 5


def test_intelligence_matches_module_output():
    """CLV, priority and actions must equal the Customer Intelligence module's own output."""
    from core.scoring import get_scorer

    path = config.PROJECT_ROOT / 'data' / 'processed' / 'customer_intelligence_merged.csv'
    if not path.is_file():
        pytest.skip('Customer Intelligence output not available')
    expected = pd.read_csv(path).set_index('customer_id')
    ours = get_scorer().customers.set_index('customer_id').loc[expected.index]
    for column in ['churn_probability', 'clv', 'clv_potential', 'expected_value_loss', 'expected_net_benefit']:
        assert (ours[column] - expected[column]).abs().max() < 1e-6, column
    for column in ['risk_tier', 'value_tier', 'persona', 'priority', 'is_high_priority', 'recommended_action',
                   'recommended_offer']:
        assert (ours[column].astype(str) == expected[column].astype(str)).all(), column
    assert (ours['priority_rank'].fillna(-1).astype(int) == expected['priority_rank'].fillna(-1).astype(int)).all()


def test_new_customer_gets_intelligence(client, customers):
    """A customer not in the bank data gets the same fields as a known customer."""
    row = record(customers.iloc[2])
    row.pop('customer_id')
    row['balance'] = 250000.0
    body = client.post('/predict', json=row, params={'explain': False}).json()
    intel = body['intelligence']
    assert intel['priority'] in {'P1 - Save now', 'P2 - Save efficiently', 'P3 - Nurture', 'P4 - Low touch'}
    assert intel['clv_potential'] > 0 and intel['recommended_action']
    assert intel['priority_rank'] is None
    assert 0 <= body['churn_probability'] <= body['churn_score'] <= 1


def test_offer_fits_products_and_open_complaints(client, customers):
    from core.scoring import get_scorer

    scored = get_scorer().customers
    offer, action = scored['recommended_offer'], scored['recommended_action']
    second_product = offer.str.contains('second product')
    is_open = scored['unresolved_complaints_12m'] > 0
    assert second_product.any()
    assert (scored.loc[second_product, 'products_number'] == 1).all()
    assert (offer.str.contains('no new product') == (scored['products_number'] >= 3)).all()
    assert (action.str.startswith('Resolve the open complaint first') == is_open).all()
    assert (offer.str.startswith('After the complaint is closed') == is_open).all()

    light = scored[(scored['persona'] == 'Light-use Customers') & (scored['products_number'] == 1) & ~is_open]
    row = record(customers[customers['customer_id'] == light['customer_id'].iloc[0]].iloc[0])
    row.update(products_number=2, complaints_12m=1, unresolved_complaints_12m=1, avg_pending_days=10.0)
    intel = client.post('/predict', json=row, params={'explain': False}).json()['intelligence']
    assert 'second product' not in intel['recommended_offer']
    assert intel['recommended_action'].startswith('Resolve the open complaint first')


def test_lookup(client, customers):
    customer_id = int(customers['customer_id'].iloc[0])
    body = client.get(f'/customers/{customer_id}').json()
    assert body['prediction']['customer_id'] == customer_id
    assert body['prediction']['intelligence']['priority']
    assert 'churn' not in body['profile']
    assert client.get('/customers/1').status_code == 404


def test_validation_rejects_bad_input(client, customers):
    bad = record(customers.iloc[0])
    bad['age'] = 12
    assert client.post('/predict', json=bad).status_code == 422
    bad = record(customers.iloc[0])
    bad['mobile_tx_12m'] += 5
    assert client.post('/predict', json=bad).status_code == 422
    bad = record(customers.iloc[0])
    bad['country'] = 'Italy'
    assert client.post('/predict', json=bad).status_code == 422


def test_batch_and_live_monitoring(client, customers):
    rows = [record(r) for _, r in customers.sample(40, random_state=2).iterrows()]
    body = client.post('/predict/batch', json={'customers': rows}).json()
    assert body['summary']['customers'] == 40
    live = client.get('/monitoring/live').json()
    assert live['status'] in {'OK', 'WARNING', 'RETRAIN'}
    assert live['requests'] >= 40


def test_what_if_does_not_count_as_live_traffic(client, customers):
    before = client.get('/monitoring/live').json()['requests']
    response = client.post('/predict', json=record(customers.iloc[0]), params={'explain': False, 'source': 'what-if'})
    assert response.status_code == 200
    assert client.get('/monitoring/live').json()['requests'] == before


def test_customers_and_portfolio(client):
    body = client.get('/customers', params={'risk_tier': 'High', 'limit': 5}).json()
    scores = [c['churn_score'] for c in body['customers']]
    assert scores == sorted(scores, reverse=True)
    assert all(c['risk_tier'] == 'High' for c in body['customers'])
    summary = client.get('/portfolio/summary').json()
    assert summary['customers'] == 10000
    assert len(summary['segments']) == 4
    assert sum(summary['priorities'].values()) == 10000
    ranked = client.get('/customers', params={'sort': 'priority', 'high_priority_only': True, 'limit': 5}).json()
    assert [c['priority_rank'] for c in ranked['customers']] == [1, 2, 3, 4, 5]


def test_monitoring_summary(client):
    if not (config.REPORTS_DIR / 'summary.json').is_file():
        pytest.skip('monitoring reports not generated')
    body = client.get('/monitoring/summary').json()
    statuses = {b['batch']: b['status'] for b in body['batches']}
    assert statuses['2026-01'] == 'OK'
    assert statuses['2026-06'] == 'RETRAIN'
    assert client.get('/monitoring/reports/2026-01').status_code == 200


def test_small_samples_do_not_raise_false_retrain(customers):
    """PSI is noisy on small batches, so unchanged data must never trigger RETRAIN."""
    from monitoring.monitor import evaluate_batch

    test = customers[customers['split'] == 'test']
    for seed in range(5):
        result = evaluate_batch(test.sample(60, random_state=seed)[INPUT_FIELDS])
        assert result['drift_method'] == 'statistical test'
        assert result['status'] != 'RETRAIN'
