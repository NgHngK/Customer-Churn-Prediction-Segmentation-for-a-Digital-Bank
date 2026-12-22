"""Prediction log in SQLite.

Free cloud containers lose their disk on restart, so the log covers the current
session only. A hosted database would keep it permanently.
"""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from core import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    customer_id TEXT,
    churn_score REAL NOT NULL,
    risk_tier TEXT NOT NULL,
    segment_id INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    features TEXT NOT NULL
)
"""


def _connect():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(config.DB_PATH)


def init():
    with closing(_connect()) as con, con:
        con.execute(SCHEMA)


def log_predictions(records, results, source):
    """records is a list of input dicts and results is the DataFrame from Scorer.score."""
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    rows = [(now, source, None if rec.get('customer_id') is None else str(rec['customer_id']),
             float(res.churn_score), res.risk_tier, int(res.segment_id), config.MODEL_VERSION,
             json.dumps(rec, default=str))
            for rec, res in zip(records, results.itertuples())]
    with closing(_connect()) as con, con:
        con.executemany('INSERT INTO predictions (created_at, source, customer_id, churn_score, risk_tier, '
                        'segment_id, model_version, features) VALUES (?, ?, ?, ?, ?, ?, ?, ?)', rows)


def recent(limit=100, sources=('api', 'batch')):
    marks = ','.join('?' * len(sources))
    with closing(_connect()) as con:
        return pd.read_sql_query(
            f'SELECT * FROM predictions WHERE source IN ({marks}) ORDER BY id DESC LIMIT ?',
            con, params=[*sources, limit])


def stats():
    with closing(_connect()) as con:
        return pd.read_sql_query(
            'SELECT source, COUNT(*) AS requests, AVG(churn_score) AS mean_score, '
            'MAX(created_at) AS last_request FROM predictions GROUP BY source', con)
