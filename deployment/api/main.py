"""Churn risk and segmentation API for bank staff tools.

Run from the deployment folder:
    uvicorn api.main:app --reload
"""
import json
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from api import store
from api.schemas import BatchInput, BatchPrediction, CustomerInput, Intelligence, Prediction
from core import config, intelligence
from core.features import INPUT_FIELDS
from core.scoring import get_scorer

_monitoring_lock = threading.Lock()


def _reports_complete():
    path = config.REPORTS_DIR / 'summary.json'
    if not path.is_file():
        return False
    batches = json.loads(path.read_text(encoding='utf-8'))['batches']
    return all((config.REPORTS_DIR / b['report']).is_file() for b in batches)


def _ensure_monitoring_reports():
    """Build the simulated monitoring reports once if they are missing."""
    with _monitoring_lock:
        if _reports_complete():
            return
        from monitoring.run_monitoring import run
        run(verbose=False)


@asynccontextmanager
async def lifespan(app):
    store.init()
    get_scorer()
    threading.Thread(target=_ensure_monitoring_reports, daemon=True).start()
    yield


app = FastAPI(
    title='Digital Bank Churn and Segmentation API',
    description='Scores churn risk with the team XGBoost model, assigns a behavioral segment with '
                'the K-Means model and adds Customer Intelligence (CLV, retention priority and '
                'recommended action). Built for the bank-staff lookup tool.',
    version='1.0.0',
    lifespan=lifespan,
)


def _clean(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value.item() if hasattr(value, 'item') else value


_INTEL_FIELDS = [f for f in Intelligence.model_fields if f != 'priority_rank']


def _intelligence(row, rank=None):
    values = {f: _clean(row[f]) for f in _INTEL_FIELDS}
    for f in ['annual_margin', 'clv', 'clv_potential', 'expected_value_loss', 'retention_cost',
              'expected_net_benefit']:
        values[f] = round(float(values[f]), 2)
    return Intelligence(**values, priority_rank=None if rank is None or pd.isna(rank) else int(rank))


def _predictions(frame, records, explain):
    scorer = get_scorer()
    results = scorer.score(frame)
    factors = scorer.explain(frame) if explain else [None] * len(frame)
    out = []
    for record, (_, row), top in zip(records, results.iterrows(), factors):
        out.append(Prediction(
            customer_id=record.get('customer_id'),
            churn_probability=round(float(row['churn_probability']), 4),
            churn_score=round(float(row['churn_score']), 4),
            churn_prediction=int(row['churn_prediction']),
            risk_tier=row['risk_tier'],
            risk_percentile=round(float(row['risk_percentile']), 4),
            segment_id=int(row['segment_id']),
            segment_name=row['segment_name'],
            intelligence=_intelligence(row),
            top_factors=top,
            model_version=config.MODEL_VERSION,
        ))
    return results, out


# --------------------------------------------------------------------- service
@app.get('/', tags=['service'])
def root():
    return {'service': app.title, 'docs': '/docs', 'health': '/health'}


@app.get('/health', tags=['service'])
def health():
    scorer = get_scorer()
    return {'status': 'ok', 'model_version': config.MODEL_VERSION,
            'customers_loaded': int(len(scorer.customers)),
            'personas': {str(k): v for k, v in scorer.intel.personas.items()},
            'monitoring_ready': (config.REPORTS_DIR / 'summary.json').is_file()}


@app.get('/model/info', tags=['service'])
def model_info():
    scorer = get_scorer()
    metrics = scorer.classifier['metrics']
    return {
        'model_version': config.MODEL_VERSION,
        'classifier': {'algorithm': type(scorer.classifier['model']).__name__,
                       'feature_set': metrics.get('dataset'), 'features': scorer.class_features,
                       'test_metrics': {k: round(float(metrics[k]), 4) for k in
                                        ['roc_auc', 'pr_auc', 'precision', 'recall', 'f1', 'accuracy']}},
        'segmentation': {'algorithm': scorer.clustering.get('model'), 'k': int(len(scorer.clustering['centroids'])),
                         'features': scorer.cluster_features,
                         'metrics': {k: round(float(v), 4) for k, v in scorer.clustering['metrics'].items()}},
        'risk_tiers': {'High': f'Churn probability ≥ {intelligence.HIGH_RISK:.0%}',
                       'Medium': f'Churn probability {intelligence.MEDIUM_RISK:.0%} to {intelligence.HIGH_RISK:.0%}',
                       'Low': f'Churn probability below {intelligence.MEDIUM_RISK:.0%}'},
        'priorities': intelligence.PRIORITY_ACTIONS,
        'train_churn_rate': round(scorer.intel.train_churn_rate, 4),
        'note': 'The classifier was trained with balanced class weights, so its raw score is higher than the '
                'real churn rate. The churn probability corrects the score back to the training churn rate '
                '(same correction as the Customer Intelligence module); risk tiers use the probability. '
                'Test metrics are for the raw score at 0.5, as reported by the model team.',
    }


# ------------------------------------------------------------------ predictions
@app.post('/predict', response_model=Prediction, tags=['prediction'])
def predict(customer: CustomerInput, explain: bool = True, source: Literal['api', 'what-if'] = 'api'):
    record = customer.model_dump()
    frame = pd.DataFrame([record])
    results, out = _predictions(frame, [record], explain)
    store.log_predictions([record], results, source)
    return out[0]


@app.post('/predict/batch', response_model=BatchPrediction, tags=['prediction'])
def predict_batch(batch: BatchInput, explain: bool = False):
    records = [c.model_dump() for c in batch.customers]
    frame = pd.DataFrame(records)
    results, out = _predictions(frame, records, explain)
    store.log_predictions(records, results, 'batch')
    summary = {'customers': len(out),
               'mean_churn_probability': round(float(results['churn_probability'].mean()), 4),
               'risk_tiers': results['risk_tier'].value_counts().to_dict(),
               'priorities': results['priority'].value_counts().to_dict(),
               'high_priority': int(results['is_high_priority'].sum()),
               'expected_value_loss': round(float(results['expected_value_loss'].sum()), 2),
               'segments': results['segment_name'].value_counts().to_dict()}
    return BatchPrediction(predictions=out, summary=summary)


# -------------------------------------------------------------------- customers
@lru_cache(maxsize=1)
def _portfolio():
    scorer = get_scorer()
    table = scorer.customers[['customer_id', 'country', 'gender', 'age', 'tenure', 'balance',
                              'products_number', 'active_member', 'preferred_channel',
                              'churn_probability', 'churn_score', 'risk_tier', 'segment_id', 'persona',
                              'clv', 'clv_potential', 'value_tier', 'expected_value_loss', 'priority',
                              'is_high_priority', 'priority_rank', 'expected_net_benefit',
                              'recommended_action']].copy()
    table['risk_percentile'] = scorer.percentile(table['churn_score'].to_numpy())
    return table.rename(columns={'persona': 'segment_name'})


Priority = Literal['P1 - Save now', 'P2 - Save efficiently', 'P3 - Nurture', 'P4 - Low touch']


@app.get('/customers', tags=['customers'])
def list_customers(risk_tier: Optional[Literal['High', 'Medium', 'Low']] = None,
                   priority: Optional[Priority] = None,
                   high_priority_only: bool = False,
                   segment_id: Optional[int] = None,
                   country: Optional[Literal['France', 'Germany', 'Spain']] = None,
                   sort: Literal['risk', 'priority', 'value_loss'] = 'risk',
                   limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    """Customers sorted by churn risk (default), by retention priority rank or by expected value loss."""
    table = _portfolio()
    if risk_tier:
        table = table[table['risk_tier'] == risk_tier]
    if priority:
        table = table[table['priority'] == priority]
    if high_priority_only:
        table = table[table['is_high_priority']]
    if segment_id is not None:
        table = table[table['segment_id'] == segment_id]
    if country:
        table = table[table['country'] == country]
    if sort == 'priority':
        table = table.sort_values(['priority_rank', 'churn_score'], ascending=[True, False], na_position='last')
    elif sort == 'value_loss':
        table = table.sort_values('expected_value_loss', ascending=False)
    else:
        table = table.sort_values('churn_score', ascending=False)
    page = table.iloc[offset:offset + limit].round(4)
    return {'total': int(len(table)), 'offset': offset, 'limit': limit,
            'customers': json.loads(page.to_json(orient='records'))}


@app.get('/customers/{customer_id}', tags=['customers'])
def get_customer(customer_id: int, explain: bool = True):
    """Look up a customer of the bank and score their current profile."""
    scorer = get_scorer()
    if customer_id not in scorer.customers.index:
        raise HTTPException(404, f'Customer {customer_id} not found')
    row = scorer.customers.loc[[customer_id]]
    record = {'customer_id': customer_id, **{k: _clean(v) for k, v in row[INPUT_FIELDS].iloc[0].items()}}
    _, out = _predictions(row[INPUT_FIELDS], [record], explain)
    rank = row['priority_rank'].iloc[0]
    out[0].intelligence.priority_rank = None if pd.isna(rank) else int(rank)
    return {'customer_id': customer_id, 'profile': record, 'prediction': out[0]}


@app.get('/sample-input', tags=['prediction'])
def sample_input(n: int = Query(20, ge=1, le=1000), seed: int = 0):
    """Customers in the /predict input format, for testing and as a CSV template."""
    scorer = get_scorer()
    rows = scorer.customers.sample(n, random_state=seed)[['customer_id'] + INPUT_FIELDS]
    return json.loads(rows.to_json(orient='records'))


@app.get('/portfolio/summary', tags=['customers'])
@lru_cache(maxsize=1)
def portfolio_summary():
    scorer = get_scorer()
    table = _portfolio()
    segments = scorer.segments.reset_index().round(4)
    kpis = {name: {k: round(float(v), 4) for k, v in values.items()}
            for name, values in scorer.intel.kpis().items()}
    priority_summary = table.groupby('priority').agg(
        customers=('customer_id', 'size'), avg_churn_probability=('churn_probability', 'mean'),
        avg_clv_potential=('clv_potential', 'mean'), expected_value_loss=('expected_value_loss', 'sum'),
        high_priority=('is_high_priority', 'sum')).round(4).reset_index()
    return {
        'customers': int(len(table)),
        'mean_churn_probability': round(float(table['churn_probability'].mean()), 4),
        'risk_tiers': table['risk_tier'].value_counts().to_dict(),
        'priorities': table['priority'].value_counts().to_dict(),
        'priority_summary': json.loads(priority_summary.to_json(orient='records')),
        'risk_value_matrix': json.loads(pd.crosstab(table['risk_tier'], table['value_tier']).to_json(orient='index')),
        'risk_by_segment': json.loads(pd.crosstab(table['segment_name'], table['risk_tier']).to_json(orient='index')),
        'risk_by_country': json.loads(pd.crosstab(table['country'], table['risk_tier']).to_json(orient='index')),
        'segments': json.loads(segments.to_json(orient='records')),
        'strategies': scorer.intel.strategies(),
        'kpis': kpis,
    }


# ------------------------------------------------------------------ monitoring
@app.get('/monitoring/summary', tags=['monitoring'])
def monitoring_summary():
    """Drift, performance and retraining status for the simulated 2026 batches."""
    path = config.REPORTS_DIR / 'summary.json'
    if not path.is_file():
        raise HTTPException(503, 'Monitoring reports are being generated. Try again in a minute.')
    return json.loads(path.read_text(encoding='utf-8'))


@app.get('/monitoring/reports/{batch}', tags=['monitoring'])
def monitoring_report(batch: str):
    """Evidently HTML report for one batch, for example 2026-03."""
    path = config.REPORTS_DIR / f'drift_report_{batch}.html'
    if not path.is_file():
        raise HTTPException(404, f'No report for {batch}')
    return FileResponse(path, media_type='text/html')


@app.get('/monitoring/live', tags=['monitoring'])
def monitoring_live(report: bool = False):
    """Data and prediction drift of recent /predict requests against the training data."""
    from monitoring.monitor import evaluate_batch

    t = config.load_thresholds()
    logged = store.recent(limit=t['live_window'])
    if len(logged) < t['live_min_requests']:
        return {'status': 'INSUFFICIENT_DATA', 'requests': int(len(logged)),
                'required': t['live_min_requests'],
                'message': f"Live drift needs at least {t['live_min_requests']} logged predictions."}
    current = pd.DataFrame([json.loads(f) for f in logged['features']])[INPUT_FIELDS]
    path = config.RUNTIME_DIR / 'live_drift_report.html'
    result = evaluate_batch(current, path)
    if report:
        return FileResponse(path, media_type='text/html')
    result.update(requests=int(len(logged)), window=t['live_window'],
                  first_request=logged['created_at'].min(), last_request=logged['created_at'].max())
    return result


@app.get('/monitoring/requests', tags=['monitoring'])
def monitoring_requests(limit: int = Query(20, ge=1, le=500)):
    """Most recent logged predictions."""
    stats = store.stats()
    logged = store.recent(limit=limit, sources=('api', 'batch', 'lookup')).drop(columns='features')
    return {'by_source': json.loads(stats.to_json(orient='records')),
            'recent': json.loads(logged.to_json(orient='records'))}
