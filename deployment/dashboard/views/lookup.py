import pandas as pd
import streamlit as st

import ui
from api_client import ApiError, cached_get, get, post

ui.setup_page('Customer lookup', 'Churn risk for next quarter, segment, customer value and the '
                                  'recommended retention action.')


@st.cache_data(ttl=600, show_spinner=False)
def example_ids():
    top = cached_get('/customers', sort='priority', limit=2)['customers']
    dormant = cached_get('/customers', segment_id=0, sort='priority', limit=1)['customers']
    low = cached_get('/customers', risk_tier='Low', limit=1, offset=500)['customers']
    return [c['customer_id'] for c in top + dormant + low]


try:
    examples = example_ids()
except ApiError as error:
    ui.api_failed(error)
    st.stop()

left, right = st.columns([1, 2], vertical_alignment='bottom')
customer_id = left.text_input('Customer ID', value=str(examples[0]), max_chars=10)
right.caption('Examples: ' + ', '.join(str(i) for i in examples))

if not customer_id.strip().isdigit():
    st.warning('Enter a numeric customer ID.')
    st.stop()

try:
    data = get(f'/customers/{customer_id.strip()}')
except ApiError as error:
    st.warning(str(error))
    st.stop()

prediction, profile = data['prediction'], data['profile']
intel = prediction['intelligence']
probability = prediction['churn_probability']

# ---------------------------------------------------------------- summary row
c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.stat('Churn probability', f'{probability:.0%}', f"Raw model score {prediction['churn_score']:.2f}")
with c2:
    ui.stat('Risk tier', prediction['risk_tier'], 'High from 35%, Medium from 15%', pill=prediction['risk_tier'])
with c3:
    share_below = min(prediction['risk_percentile'], 0.999)
    ui.stat('Risk rank', f"Top {max(1, round((1 - prediction['risk_percentile']) * 100))}%",
            f'Higher than {share_below:.1%} of customers')
with c4:
    ui.stat('Segment', prediction['segment_name'], f"Cluster {prediction['segment_id']} of the K-Means model")

st.write('')
left, right = st.columns([3, 2], gap='large')

# -------------------------------------------------------------- score drivers
with left:
    st.markdown('#### What drives this score')
    factors = pd.DataFrame(prediction['top_factors'])
    factors['name'] = factors['feature'].map(ui.label)
    factors['shown'] = factors['value'].map(lambda v: '—' if v is None else (f'{v:,.2f}' if isinstance(v, float) else str(v)))
    factors = factors.iloc[::-1]
    fig = ui.go.Figure()
    for direction, color in [('raises risk', ui.RAISES), ('lowers risk', ui.LOWERS)]:
        part = factors[factors['direction'] == direction]
        fig.add_bar(x=part['impact'], y=part['name'], orientation='h', width=0.5,
                    name=direction.capitalize(), marker=dict(color=color, cornerradius=4),
                    customdata=part[['shown']],
                    hovertemplate='%{y}<br>Value: %{customdata[0]}<br>' + direction + ' (%{x:+.2f})<extra></extra>')
    fig.update_yaxes(categoryorder='array', categoryarray=list(factors['name']))
    fig.add_vline(x=0, line_color=ui.AXIS, line_width=1)
    ui.style_figure(fig, height=290)
    fig.update_xaxes(title_text='Contribution to the score (log-odds)', title_font=dict(color=ui.INK_2, size=11),
                     showgrid=True, gridcolor=ui.GRID)
    fig.update_yaxes(showgrid=False)
    ui.show_figure(fig)
    st.caption('SHAP contributions of the five strongest inputs, shown with the customer value on hover.')

# ------------------------------------------------------------ intelligence
with right:
    st.markdown('#### Retention priority')
    rank = intel.get('priority_rank')
    note = f' &nbsp; rank {rank:,} of the bank\'s high-priority list' if rank else ''
    st.markdown(ui.badge(intel['priority']) + f'<span style="color:{ui.INK_2};font-size:0.85rem">{note}</span>',
                unsafe_allow_html=True)
    st.write('')
    a, b = st.columns(2)
    with a:
        ui.field('Value tier', f"{intel['value_tier']} (potential CLV {ui.euro(intel['clv_potential'])})")
        ui.field('Value at risk', ui.euro(intel['expected_value_loss']))
    with b:
        ui.field('Lifetime value at current risk', ui.euro(intel['clv']))
        ui.field('Retention cost / net benefit',
                 f"{ui.euro(intel['retention_cost'])} / {ui.euro(intel['expected_net_benefit'])}")
    ui.field('Recommended action', intel['recommended_action'])
    ui.field('Offer', intel['recommended_offer'])
    ui.field('Channel', intel['recommended_channel'])
    st.caption('From the Customer Intelligence module: priority combines the risk tier with potential CLV '
               '(5 years, 10% discount rate).')

# ------------------------------------------------------------------ profile
st.markdown('#### Customer profile')
groups = {
    'Account': ['country', 'gender', 'age', 'tenure', 'credit_score', 'estimated_salary', 'balance',
                'products_number', 'credit_card', 'active_member'],
    'Activity in 2025': ['preferred_channel', 'recency_days', 'active_months_2025', 'avg_monthly_tx_2025',
                         'avg_monthly_logins_2025', 'tx_amount_12m', 'mobile_tx_12m', 'atm_tx_12m',
                         'branch_tx_12m', 'net_cashflow_12m'],
    'Service': ['failed_tx_12m', 'complaints_12m', 'unresolved_complaints_12m', 'avg_resolution_days',
                'avg_pending_days', 'avg_csat_score', 'tx_trend_slope_12m', 'login_trend_slope_12m'],
}


def fmt(name, value):
    if value is None:
        return '—'
    if name in {'credit_card', 'active_member'}:
        return 'Yes' if value else 'No'
    if isinstance(value, float):
        return f'{value:,.2f}'
    if isinstance(value, int) and name not in {'age', 'tenure', 'credit_score'}:
        return f'{value:,}'
    return str(value)


for column, (title, fields) in zip(st.columns(3), groups.items()):
    table = pd.DataFrame({'Field': [ui.label(f) for f in fields],
                          'Value': [fmt(f, profile.get(f)) for f in fields]})
    column.markdown(f'**{title}**')
    column.dataframe(table, hide_index=True, use_container_width=True)

# --------------------------------------------------------------- what-if
with st.expander('Scenario: how would the risk change?'):
    st.caption('Change a few fields and score the edited profile. The customer record itself is not changed.')
    a, b, c = st.columns(3)
    edited = dict(profile)
    edited['active_member'] = int(a.selectbox('Active member', [1, 0], index=[1, 0].index(profile['active_member']),
                                              format_func=lambda v: 'Yes' if v else 'No'))
    edited['products_number'] = int(a.number_input('Products held', 1, 4, profile['products_number']))
    edited['complaints_12m'] = int(b.number_input('Complaints (12m)', 0, 20, profile['complaints_12m']))
    edited['unresolved_complaints_12m'] = int(b.number_input(
        'Open complaints', 0, 20, min(profile['unresolved_complaints_12m'], edited['complaints_12m'])))
    edited['recency_days'] = int(c.number_input('Days since last transaction', 0, 366, profile['recency_days']))
    edited['avg_monthly_logins_2025'] = float(c.number_input(
        'App logins per month', 0.0, 200.0, float(profile['avg_monthly_logins_2025']), step=1.0))
    if st.button('Score scenario', type='primary'):
        try:
            result = post('/predict', edited, explain=False)
            delta = result['churn_probability'] - probability
            x, y, z = st.columns(3)
            with x:
                ui.stat('Scenario churn probability', f"{result['churn_probability']:.0%}",
                        f'{delta * 100:+.0f} points against now')
            with y:
                ui.stat('Scenario risk tier', result['risk_tier'], pill=result['risk_tier'])
            with z:
                ui.stat('Scenario priority', result['intelligence']['priority'],
                        pill=result['intelligence']['priority'])
        except ApiError as error:
            st.warning(str(error))
