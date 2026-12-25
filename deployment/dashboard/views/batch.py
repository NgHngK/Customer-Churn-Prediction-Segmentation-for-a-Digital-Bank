import hashlib
import re

import numpy as np
import pandas as pd
import streamlit as st

import ui
from api_client import ApiError, cached_get, post

CHUNK = 1000
MAX_ROWS = 5000
RESULTS = ['churn_probability', 'risk_tier', 'priority', 'value_tier', 'clv_potential', 'expected_value_loss',
           'segment_name', 'recommended_action', 'recommended_offer', 'recommended_channel', 'churn_score',
           'risk_percentile', 'segment_id', 'clv', 'is_high_priority']


def readable(error, start):
    return re.sub(r'customers\.(\d+)\.(\w+)',
                  lambda m: f'line {start + int(m[1]) + 2}, {ui.label(m[2])}', str(error))


def score(data, columns):
    records = data[columns].astype(object).replace({np.nan: None}).to_dict('records')
    predictions = []
    bar = st.progress(0.0, text=f'Scoring {len(records):,} customers')
    try:
        for start in range(0, len(records), CHUNK):
            chunk = records[start:start + CHUNK]
            try:
                predictions.extend(post('/predict/batch', {'customers': chunk})['predictions'])
            except ApiError as error:
                raise ApiError(readable(error, start)) from error
            bar.progress(min((start + CHUNK) / len(records), 1.0), text=f'Scoring {len(records):,} customers')
    finally:
        bar.empty()
    scored = pd.json_normalize(predictions, sep='_')
    scored.columns = [c.removeprefix('intelligence_') for c in scored.columns]
    kept = data.drop(columns=[c for c in RESULTS if c in data.columns]).reset_index(drop=True)
    output = pd.concat([kept, scored[RESULTS]], axis=1)
    order = output['priority'].map(ui.PRIORITY_ORDER.index)
    return output.assign(_order=order).sort_values(
        ['_order', 'expected_value_loss'], ascending=[True, False]).drop(columns='_order').reset_index(drop=True)


def show_results(name, output):
    high = int((output['risk_tier'] == 'High').sum())
    ui.section('Results', name)
    ui.kpis([
        ('Customers scored', f'{len(output):,}', f"{output['churn_probability'].mean():.1%} predicted churn rate"),
        ('High risk', f'{high:,}', f'{high / len(output):.0%} of the file'),
        ('High priority', f"{int(output['is_high_priority'].sum()):,}", 'Worth more than they cost to keep'),
        ('Value at risk', ui.euro(output['expected_value_loss'].sum()), 'Churn probability times lifetime value'),
    ])
    with st.container(horizontal=True, vertical_alignment='center'):
        st.caption('Most important customers first. The download also has the original columns.', width='content')
        st.download_button('Download results (CSV)', output.to_csv(index=False).encode('utf-8-sig'),
                           file_name='scored_customers.csv', mime='text/csv', type='primary',
                           icon=':material/download:', on_click='ignore')
    columns = ['customer_id', 'priority', 'churn_probability', 'risk_tier', 'expected_value_loss', 'segment_name',
               'recommended_action']
    shown = output.assign(churn_probability=output['churn_probability'] * 100)
    st.dataframe(shown, hide_index=True, width='stretch', height=460,
                 column_order=[c for c in columns if c in output], column_config={
                     'customer_id': st.column_config.NumberColumn('Customer', format='%d'),
                     'priority': 'Priority', 'risk_tier': 'Risk', 'segment_name': 'Segment',
                     'churn_probability': st.column_config.ProgressColumn('Churn probability', min_value=0,
                                                                          max_value=100, format='%.0f%%'),
                     'expected_value_loss': st.column_config.NumberColumn('Value at risk', format='€%,.0f'),
                     'recommended_action': 'Recommended action'})


ui.page_header('Score a file', 'Upload a CSV of customers to get their churn risk, priority and next action.')
template = pd.DataFrame(cached_get('/sample-input', n=20))
required = [c for c in template.columns if c != 'customer_id']

left, right = st.columns([1, 2])
with left, ui.card('template'):
    ui.heading('1. Prepare the file', f'Use the template columns. Up to {MAX_ROWS:,} customers per file.')
    st.download_button('Download template', template.to_csv(index=False).encode('utf-8-sig'),
                       file_name='customer_template.csv', mime='text/csv', icon=':material/download:', on_click='ignore')
    with st.expander(f'{len(required)} required columns'):
        ui.table(['Column', 'Meaning'], [(c, ui.label(c)) for c in required])
with right, ui.card('upload'):
    ui.heading('2. Upload and score')
    upload = st.file_uploader('Customer file (CSV)', type='csv', label_visibility='collapsed')
    if upload is not None:
        problem, data = None, None
        try:
            data = pd.read_csv(upload)
        except Exception as error:
            problem = f'The file could not be read as CSV. {error}'
        if data is not None:
            missing = [c for c in required if c not in data.columns]
            if missing:
                problem = f"The file is missing {len(missing)} columns: {', '.join(missing)}."
            elif data.empty:
                problem = 'The file has no customers.'
            elif len(data) > MAX_ROWS:
                problem = f'The file has {len(data):,} customers. Split it into files of up to {MAX_ROWS:,}.'
        if problem:
            st.error(problem)
        else:
            token = hashlib.md5(upload.getvalue()).hexdigest()
            done = st.session_state.get('batch', {}).get('token') == token
            st.success(f'{len(data):,} customers, all required columns found.', icon=':material/check_circle:')
            if st.button('Score again' if done else f'Score {len(data):,} customers', type='secondary' if done else 'primary'):
                try:
                    output = score(data, [c for c in template.columns if c in data.columns])
                    st.session_state['batch'] = {'token': token, 'name': upload.name, 'output': output}
                except ApiError as error:
                    st.error(f'The file was not scored. {error}')

if 'batch' in st.session_state:
    show_results(st.session_state['batch']['name'], st.session_state['batch']['output'])
