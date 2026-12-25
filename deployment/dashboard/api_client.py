import os
import time

import requests
import streamlit as st


def _setting(name, default=None):
    if os.getenv(name):
        return os.getenv(name)
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


API_URL = _setting('API_URL', 'http://127.0.0.1:8000').rstrip('/').replace('//localhost', '//127.0.0.1')
PUBLIC_API_URL = (_setting('PUBLIC_API_URL') or API_URL).rstrip('/')
IS_LOCAL = '//127.0.0.1' in API_URL
WAKE_SECONDS = 5 if IS_LOCAL else 120
TIMEOUT = 60
RETRY_STATUS = {502, 503, 504}
RETRY_DELAYS = [0.2, 1, 3]
SESSION = requests.Session()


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


def _request(method, path, timeout=TIMEOUT, delays=RETRY_DELAYS, **kwargs):
    for delay in [*delays, None]:
        try:
            response = SESSION.request(method, f'{API_URL}{path}', timeout=timeout, **kwargs)
        except requests.RequestException as error:
            if delay is None:
                raise ApiError(f'Cannot reach {API_URL} ({error.__class__.__name__}).') from error
        else:
            if response.ok:
                return response.json()
            if delay is None or response.status_code not in RETRY_STATUS:
                raise ApiError(_error_message(response))
        time.sleep(delay)


def get(path, **params):
    return _request('GET', path, params=params)


def post(path, payload, **params):
    return _request('POST', path, json=payload, params=params)


@st.cache_data(ttl=1800, max_entries=500, show_spinner='Loading')
def cached_get(path, **params):
    return get(path, **params)


@st.cache_data(ttl=60, show_spinner=False)
def health():
    return _request('GET', '/health', timeout=10, delays=[])


def connect():
    started = time.monotonic()
    text = 'Starting the scoring service. This can take about a minute after a quiet period.'
    bar = st.progress(0.0, text=text)
    try:
        while True:
            time.sleep(2)
            elapsed = time.monotonic() - started
            bar.progress(min(elapsed / WAKE_SECONDS, 1.0), text=text)
            try:
                return health()
            except ApiError:
                if elapsed >= WAKE_SECONDS:
                    raise
    finally:
        bar.empty()
