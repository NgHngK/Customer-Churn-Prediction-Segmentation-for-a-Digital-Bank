import pandas as pd
import streamlit as st

import ui
from api_client import PUBLIC_API_URL, ApiError, cached_get

ui.setup_page('Model information', 'What the deployed models are, how well they performed and their limits.')

try:
    info = cached_get('/model/info')
except ApiError as error:
    ui.api_failed(error)
    st.stop()

clf, seg = info['classifier'], info['segmentation']
metrics = clf['test_metrics']

st.markdown('#### Churn model')
algorithm = {'XGBClassifier': 'XGBoost'}.get(clf['algorithm'], clf['algorithm'])
st.markdown(f"{algorithm} on the **{clf['feature_set']}** feature set ({len(clf['features'])} inputs), "
            'selected by ROC-AUC among Logistic Regression, Random Forest and XGBoost. '
            'Scores were checked to match the saved model exactly.')
cols = st.columns(5)
for column, (name, key) in zip(cols, [('ROC-AUC', 'roc_auc'), ('PR-AUC', 'pr_auc'), ('Precision', 'precision'),
                                      ('Recall', 'recall'), ('F1', 'f1')]):
    with column:
        ui.stat(name, f'{metrics[key]:.3f}', 'Test set, 2,000 customers')
st.caption(info['note'])

st.markdown('#### Risk tiers')
st.dataframe(pd.DataFrame(info['risk_tiers'].items(), columns=['Tier', 'Rule']), hide_index=True)

st.markdown('#### Segmentation model')
st.markdown(f"{seg['algorithm']} with k = {seg['k']} on {len(seg['features'])} behavioral and profile inputs, "
            'standard scaling. Chosen by silhouette score, stability and minimum cluster size.')
cols = st.columns(4)
for column, (name, key, fmt) in zip(cols, [('Silhouette', 'silhouette', '{:.3f}'),
                                           ('Davies-Bouldin', 'davies_bouldin', '{:.3f}'),
                                           ('Stability', 'stability', '{:.3f}'),
                                           ('Smallest cluster', 'min_cluster_share', '{:.1%}')]):
    with column:
        ui.stat(name, fmt.format(seg['metrics'][key]))

with st.expander('Model inputs'):
    a, b = st.columns(2)
    a.markdown('**Churn model**')
    a.dataframe(pd.DataFrame({'Input': [ui.label(f) for f in clf['features']]}), hide_index=True,
                use_container_width=True)
    b.markdown('**Segmentation model**')
    b.dataframe(pd.DataFrame({'Input': [ui.label(f) for f in seg['features']]}), hide_index=True,
                use_container_width=True)

st.markdown('#### Limits')
st.markdown(
    '- Behavior data is simulated from team assumptions on top of the Kaggle customers, so the scores describe '
    'that simulation, not real bank customers.\n'
    '- The churn label is assumed to mean leaving in Q1 2026; the Kaggle data has no date.\n'
    '- The score ranks customers by risk. It is higher than the true churn probability because the model was '
    'trained with balanced class weights.\n'
    '- The segmentation has two groups of very different size, so it separates low-activity customers '
    'but not the types within the large group.\n'
    '- The prediction log lives in the running container and is cleared when the service restarts.')

st.markdown('#### API')
st.markdown(f'Interactive documentation: [{PUBLIC_API_URL}/docs]({PUBLIC_API_URL}/docs)')
