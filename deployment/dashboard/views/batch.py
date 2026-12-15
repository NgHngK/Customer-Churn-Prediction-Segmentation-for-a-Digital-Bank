import numpy as np
import pandas as pd
import streamlit as st

import ui
from api_client import ApiError, cached_get, post

ui.setup_page('Batch scoring', 'Upload a CSV of customers to score them all at once. '
                               'Every row is checked against the input rules before scoring.')

CHUNK = 1000
MAX_ROWS = 5000

try:
    template = pd.DataFrame(cached_get('/sample-input', n=20))
except ApiError as error:
    ui.api_failed(error)
    st.stop()

left, right = st.columns([2, 1], vertical_alignment='bottom')
left.markdown('The file needs the columns of the template. `customer_id` is optional; empty cells are allowed '
              'for trend, complaint resolution and satisfaction fields.')
right.download_button('Download template (20 customers)', template.to_csv(index=False).encode('utf-8'),
                      file_name='batch_template.csv', mime='text/csv')

upload = st.file_uploader('Customer file (CSV)', type='csv')
if upload is None:
    st.stop()

try:
    data = pd.read_csv(upload)
except Exception as error:  # malformed file
    st.error(f'Could not read the file: {error}')
    st.stop()

required = [c for c in template.columns if c != 'customer_id']
missing = [c for c in required if c not in data.columns]
if missing:
    st.error('Missing columns: ' + ', '.join(missing))
    st.stop()
if len(data) > MAX_ROWS:
    st.error(f'The file has {len(data):,} rows. The limit is {MAX_ROWS:,} per upload.')
    st.stop()

st.caption(f'{len(data):,} rows read.')
if not st.button('Score customers', type='primary'):
    st.stop()

columns = [c for c in template.columns if c in data.columns]
records = data[columns].replace({np.nan: None}).to_dict('records')
predictions = []
progress = st.progress(0.0, text='Scoring')
for start in range(0, len(records), CHUNK):
    chunk = records[start:start + CHUNK]
    try:
        result = post('/predict/batch', {'customers': chunk})
    except ApiError as error:
        progress.empty()
        st.error(f'Rows {start + 1}-{start + len(chunk)} were rejected: {error}')
        st.caption('Field paths read as customers.<row in this chunk>.<field>.')
        st.stop()
    predictions.extend(result['predictions'])
    progress.progress(min(1.0, (start + len(chunk)) / len(records)), text='Scoring')
progress.empty()

scored = pd.DataFrame(predictions).drop(columns=['top_factors', 'model_version'])
output = pd.concat([data.reset_index(drop=True), scored.drop(columns=['customer_id'])], axis=1)

counts = scored['risk_tier'].value_counts()
c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.stat('Customers scored', f'{len(scored):,}')
for column, tier in zip([c2, c3, c4], ['High', 'Medium', 'Low']):
    with column:
        ui.stat(f'{tier} risk', f'{counts.get(tier, 0):,}', f'{counts.get(tier, 0) / len(scored):.0%} of the file')

st.write('')
st.dataframe(output.sort_values('churn_score', ascending=False), hide_index=True, use_container_width=True,
             height=420, column_config={
                 'churn_score': st.column_config.ProgressColumn('Risk score', min_value=0, max_value=1, format='%.2f'),
                 'risk_percentile': st.column_config.NumberColumn('Risk percentile', format='percent'),
             })
st.download_button('Download scored file (CSV)', output.to_csv(index=False).encode('utf-8'),
                   file_name='scored_customers.csv', mime='text/csv', type='primary')
