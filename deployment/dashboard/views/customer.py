import streamlit as st

import ui
from api_client import ApiError, cached_get, post

PROFILE = {
    'Account': ['country', 'gender', 'age', 'tenure', 'credit_score', 'estimated_salary', 'balance',
                'products_number', 'credit_card', 'active_member'],
    'Activity in 2025': ['preferred_channel', 'recency_days', 'active_months_2025', 'avg_monthly_tx_2025',
                         'avg_monthly_logins_2025', 'tx_amount_12m', 'net_cashflow_12m', 'mobile_tx_12m',
                         'atm_tx_12m', 'branch_tx_12m'],
    'Service': ['complaints_12m', 'unresolved_complaints_12m', 'avg_resolution_days', 'avg_pending_days',
                'avg_csat_score', 'failed_tx_12m', 'tx_trend_slope_12m', 'login_trend_slope_12m'],
}


def open_customer(customer):
    st.switch_page('views/customer.py', query_params={'id': str(customer)})


def suggestions():
    ui.heading('Top of the retention list')
    with st.container(horizontal=True):
        for item in cached_get('/customers', sort='priority', limit=5)['customers']:
            if st.button(str(item['customer_id']), key=f"suggest-{item['customer_id']}"):
                open_customer(item['customer_id'])


customer_id = st.query_params.get('id') or st.session_state.get('last_customer')
if not customer_id:
    ui.page_header('Customer profile', 'Search for a customer ID in the sidebar, or pick one from the worklist.')
    suggestions()
    st.stop()

customer_id = str(customer_id).strip()
data = None
if customer_id.isdigit():
    try:
        data = cached_get(f'/customers/{customer_id}')
    except ApiError as error:
        if 'not found' not in str(error):
            raise
if data is None:
    ui.page_header('Customer profile', 'Search for a customer ID in the sidebar, or pick one from the worklist.')
    st.warning(f'No customer has the ID {customer_id}. Check the number and search again.')
    suggestions()
    st.stop()

st.session_state['last_customer'] = customer_id
if st.query_params.get('id') != customer_id:
    st.query_params['id'] = customer_id
prediction, profile = data['prediction'], data['profile']
intel, probability = prediction['intelligence'], prediction['churn_probability']

queue = st.session_state.get('queue', [])
position = queue.index(int(customer_id)) if int(customer_id) in queue else None
with st.container(horizontal=True, vertical_alignment='center', horizontal_alignment='distribute'):
    if st.button('Worklist', icon=':material/arrow_back:', type='tertiary'):
        st.switch_page('views/worklist.py', query_params=st.session_state.get('worklist_filters', {}))
    if position is not None:
        with st.container(horizontal=True, vertical_alignment='center', width='content'):
            st.caption(f'{position + 1} of {len(queue)} on this page', width='content')
            if st.button('Previous', icon=':material/chevron_left:', disabled=position == 0):
                open_customer(queue[position - 1])
            if st.button('Next', icon=':material/chevron_right:', icon_position='right',
                         disabled=position == len(queue) - 1):
                open_customer(queue[position + 1])

ui.page_header(f'Customer {customer_id}',
               f"{profile['gender']}, {profile['age']}, {profile['country']} · with the bank for "
               f"{profile['tenure']} {'year' if profile['tenure'] == 1 else 'years'} · {prediction['segment_name']}")

rank = intel.get('priority_rank')
below = min(prediction['risk_percentile'], 0.99)
ui.kpis([
    ('Churn probability, next quarter', f'{probability:.0%}', ui.risk_scale(probability)),
    ('Risk', ui.badge(prediction['risk_tier']), f'Higher than {below:.0%} of customers'),
    ('Retention priority', ui.badge(intel['priority']), f'Number {rank:,} on the list' if rank else 'Not on the high-priority list'),
    ('Value at risk', ui.euro(intel['expected_value_loss']), f"{intel['value_tier']} value customer"),
])

with ui.grid('half-action'):
    left, right = st.columns(2)
with left, ui.hero('action'):
    ui.heading('What to do')
    ui.steps([('Action', intel['recommended_action']), ('Offer', intel['recommended_offer']),
              ('Channel', intel['recommended_channel'])], lead=True)
    ui.facts([('Retention cost', ui.euro(intel['retention_cost'])),
              ('Expected net benefit', ui.euro(intel['expected_net_benefit']))])
with right, ui.card('drivers'):
    ui.heading('Why this score', 'The five inputs with the largest effect on this customer. Longer bars matter more.')
    ui.charts.show(ui.charts.drivers(prediction['top_factors']), 'drivers')

details, value, what_if = st.tabs(['Customer details', 'Customer value', 'What if'])

with details:
    for column, (title, fields) in zip(st.columns(3), PROFILE.items()):
        with column, ui.card(f'profile-{title.split()[0].lower()}'):
            ui.heading(title)
            ui.table(['Field', 'Value'], [(ui.label(f), ui.value_text(f, profile.get(f))) for f in fields], numeric=(1,))

with value, ui.card('value'):
    ui.facts([('Annual margin', ui.euro(intel['annual_margin'])),
              ('Lifetime value if the customer stays', ui.euro(intel['clv_potential'])),
              ('Lifetime value at current risk', ui.euro(intel['clv'])),
              ('Value at risk', ui.euro(intel['expected_value_loss']))])
    st.caption('Lifetime value covers five years at a 10% discount rate.')


@st.fragment
def what_if_test():
    ui.heading('Test a change', 'See how the score would move if the customer changed. Nothing is saved.')
    with st.form(f'what-if-{customer_id}', border=False):
        a, b, c = st.columns(3)
        active = a.selectbox('Active member', ['Yes', 'No'], index=0 if profile['active_member'] else 1)
        products = a.number_input('Products held', 1, 4, profile['products_number'])
        complaints = b.number_input('Complaints (12m)', 0, max(20, profile['complaints_12m']), profile['complaints_12m'])
        unresolved = b.number_input('Open complaints', 0, max(20, profile['unresolved_complaints_12m']),
                                    profile['unresolved_complaints_12m'])
        recency = c.number_input('Days since last transaction', 0, 366, profile['recency_days'])
        logins = c.number_input('App logins per month', 0.0, 200.0, float(profile['avg_monthly_logins_2025']), step=1.0)
        submitted = st.form_submit_button('Recalculate', type='primary')
    if submitted and unresolved > complaints:
        st.warning('Open complaints cannot be higher than total complaints.')
    elif submitted:
        scenario = {**profile, 'active_member': int(active == 'Yes'), 'products_number': int(products),
                    'complaints_12m': int(complaints), 'unresolved_complaints_12m': int(unresolved),
                    'recency_days': int(recency), 'avg_monthly_logins_2025': float(logins)}
        try:
            result = post('/predict', scenario, explain=False, source='what-if')
        except ApiError as error:
            st.warning(str(error))
        else:
            change = (result['churn_probability'] - probability) * 100
            after = result['intelligence']
            ui.table(['', 'Now', 'After the change'], [
                ('Churn probability', f'{probability:.0%}', f"{result['churn_probability']:.0%} ({change:+.0f} points)"),
                ('Risk', ui.badge(prediction['risk_tier']), ui.badge(result['risk_tier'])),
                ('Retention priority', ui.badge(intel['priority']), ui.badge(after['priority'])),
                ('Value at risk', ui.euro(intel['expected_value_loss']), ui.euro(after['expected_value_loss'])),
            ])


with what_if, ui.card('what-if'):
    what_if_test()
