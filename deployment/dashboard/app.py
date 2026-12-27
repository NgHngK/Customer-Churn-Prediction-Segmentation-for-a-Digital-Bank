from pathlib import Path

import streamlit as st

import ui
from api_client import ApiError, connect, health

ASSETS = Path(__file__).resolve().parent / 'assets'

st.set_page_config(page_title='Customer Retention Desk', page_icon=str(ASSETS / 'icon.svg'), layout='wide', initial_sidebar_state=270)
ui.apply_theme()
st.logo(str(ASSETS / 'logo.svg'), icon_image=str(ASSETS / 'icon.svg'), size='large')

customer_page = st.Page('views/customer.py', title='Customer profile', url_path='customer', icon=':material/person:')
navigation = st.navigation({
    'Retention': [
        st.Page('views/overview.py', title='Overview', icon=':material/dashboard:', default=True),
        st.Page('views/campaign.py', title='Campaign & strategy', url_path='campaign', icon=':material/campaign:'),
        st.Page('views/worklist.py', title='Worklist', url_path='worklist', icon=':material/checklist:'),
        customer_page,
        st.Page('views/batch.py', title='Score a file', url_path='batch', icon=':material/upload_file:'),
    ],
    'Model': [
        st.Page('views/monitoring.py', title='Monitoring', url_path='monitoring', icon=':material/monitoring:'),
        st.Page('views/model_info.py', title='About the model', url_path='model', icon=':material/info:'),
    ],
})

with st.sidebar:
    with st.form('find_customer', border=False, clear_on_submit=True):
        wanted = st.text_input('Find a customer', placeholder='Customer ID', max_chars=10)
        if st.form_submit_button('Open profile', width='stretch') and wanted.strip():
            st.switch_page(customer_page, query_params={'id': wanted.strip()})
    service = st.empty()

try:
    waiting = st.empty()
    try:
        status = health()
    except ApiError:
        with waiting.container():
            message = st.container()
            ui.skeleton()
        try:
            with message:
                status = connect()
        finally:
            waiting.empty()
    service.caption(f":material/check_circle: Scoring service online  \n{status['customers_loaded']:,} customers loaded")
    navigation.run()
except ApiError as error:
    service.caption(':material/error: Scoring service problem')
    ui.api_failed(error)
