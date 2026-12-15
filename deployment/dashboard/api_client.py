"""Small HTTP client for the churn API."""
import os

import requests
import streamlit as st

API_URL = os.getenv('API_URL', 'http://localhost:8000').rstrip('/')
# Link shown to users for HTML reports; the API may be reached internally by another name
PUBLIC_API_URL = os.getenv('PUBLIC_API_URL', API_URL).rstrip('/')
TIMEOUT = 90  # free-tier services can take time to wake up


class ApiError(Exception):
    pass


def _error_message(response):
    try:
        detail = response.json().get('detail')
    except ValueError:
        return f'API error {response.status_code}'
    if isinstance(detail, list):
        parts = []
        for item in detail[:5]:
            where = '.'.join(str(p) for p in item.get('loc', []) if p != 'body')
            parts.append(f"{where}: {item.get('msg')}" if where else item.get('msg', ''))
        return '; '.join(parts)
    return str(detail)


def get(path, **params):
    try:
        response = requests.get(f'{API_URL}{path}', params=params, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise ApiError(f'Cannot reach the API at {API_URL}. {exc.__class__.__name__}') from exc
    if not response.ok:
        raise ApiError(_error_message(response))
    return response.json()


def post(path, payload, **params):
    try:
        response = requests.post(f'{API_URL}{path}', json=payload, params=params, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise ApiError(f'Cannot reach the API at {API_URL}. {exc.__class__.__name__}') from exc
    if not response.ok:
        raise ApiError(_error_message(response))
    return response.json()


@st.cache_data(ttl=300, show_spinner=False)
def cached_get(path, **params):
    return get(path, **params)
