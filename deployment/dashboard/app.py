"""Customer Retention Desk: Streamlit front end for bank staff.

Run from the deployment/dashboard folder:
    streamlit run app.py
Set API_URL to the FastAPI service (default http://localhost:8000).
"""
import streamlit as st

from api_client import API_URL, ApiError, cached_get

st.set_page_config(page_title='Customer Retention Desk', layout='wide', initial_sidebar_state='expanded')

pages = [
    st.Page('views/lookup.py', title='Customer lookup', url_path='lookup', default=True),
    st.Page('views/portfolio.py', title='Risk portfolio', url_path='portfolio'),
    st.Page('views/batch.py', title='Batch scoring', url_path='batch'),
    st.Page('views/monitoring.py', title='Model monitoring', url_path='monitoring'),
    st.Page('views/model_info.py', title='Model information', url_path='model'),
]

with st.sidebar:
    st.markdown('**Customer Retention Desk**')
    st.caption('Churn risk and customer segments for retention teams')

navigation = st.navigation(pages)

with st.sidebar:
    st.divider()
    try:
        health = cached_get('/health')
        st.caption(f"API connected · model {health['model_version']}")
    except ApiError:
        st.caption(f'API not reachable at {API_URL}')
    st.caption('Data: Kaggle bank customers with simulated 2025 behavior. '
               'Scores support decisions; they do not replace them.')

navigation.run()
