import pandas as pd
import streamlit as st

import ui
from api_client import ApiError, cached_get

ui.setup_page('Risk portfolio', 'All 10,000 customers scored by the deployed model.')

try:
    summary = cached_get('/portfolio/summary')
except ApiError as error:
    ui.api_failed(error)
    st.stop()

tiers = summary['risk_tiers']
total = summary['customers']
c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.stat('Customers', f'{total:,}')
with c2:
    ui.stat('High risk', f"{tiers.get('High', 0):,}", f"{tiers.get('High', 0) / total:.1%} of customers")
with c3:
    ui.stat('Medium risk', f"{tiers.get('Medium', 0):,}", f"{tiers.get('Medium', 0) / total:.1%} of customers")
with c4:
    ui.stat('Average risk score', f"{summary['mean_churn_score']:.2f}", 'Ranks risk; not a churn rate')

st.write('')


def tier_mix_chart(table):
    """100% horizontal bars: share of each risk tier per group."""
    frame = pd.DataFrame(table).T.reindex(columns=ui.TIER_ORDER).fillna(0)
    shares = frame.div(frame.sum(axis=1), axis=0)
    fig = ui.go.Figure()
    for tier in ui.TIER_ORDER:
        fig.add_bar(y=shares.index, x=shares[tier], name=tier, orientation='h', width=0.45,
                    marker=dict(color=ui.STATUS[tier], line=dict(color='#ffffff', width=2)),
                    customdata=frame[tier],
                    hovertemplate='%{y}<br>' + tier + ': %{x:.1%} (%{customdata:,.0f} customers)<extra></extra>')
    fig.update_layout(barmode='stack')
    ui.style_figure(fig, height=230)
    fig.update_xaxes(tickformat='.0%', range=[0, 1], showgrid=True, gridcolor=ui.GRID)
    fig.update_yaxes(showgrid=False)
    return fig


left, right = st.columns(2, gap='large')
with left:
    ui.chart_title('Risk tier mix by segment')
    ui.show_figure(tier_mix_chart(summary['risk_by_segment']))
with right:
    ui.chart_title('Risk tier mix by country')
    ui.show_figure(tier_mix_chart(summary['risk_by_country']))

st.markdown('#### Segments')
segments = pd.DataFrame(summary['segments'])
segments = segments[['segment_name', 'customers', 'share', 'churn_rate', 'avg_churn_score',
                     'avg_monthly_tx_2025', 'avg_monthly_logins_2025', 'recency_days', 'balance', 'age']]
st.dataframe(segments, hide_index=True, use_container_width=True, column_config={
    'segment_name': 'Segment', 'customers': st.column_config.NumberColumn('Customers', format='localized'),
    'share': st.column_config.NumberColumn('Share', format='percent'),
    'churn_rate': st.column_config.NumberColumn('Churn rate in 2025 data', format='percent'),
    'avg_churn_score': st.column_config.NumberColumn('Avg risk score', format='%.2f'),
    'avg_monthly_tx_2025': st.column_config.NumberColumn('Transactions / month', format='%.1f'),
    'avg_monthly_logins_2025': st.column_config.NumberColumn('Logins / month', format='%.1f'),
    'recency_days': st.column_config.NumberColumn('Days since last tx', format='%.0f'),
    'balance': st.column_config.NumberColumn('Avg balance (EUR)', format='%,.0f'),
    'age': st.column_config.NumberColumn('Avg age', format='%.0f'),
})

st.markdown('#### Customers to review')
segment_names = {s['segment_name']: int(s['segment_id']) for s in summary['segments']}
f1, f2, f3, f4 = st.columns(4)
tier = f1.selectbox('Risk tier', ['High', 'Medium', 'Low', 'All'])
segment = f2.selectbox('Segment', ['All'] + list(segment_names))
country = f3.selectbox('Country', ['All', 'France', 'Germany', 'Spain'])
limit = f4.selectbox('Rows', [50, 100, 250, 500])

params = {'limit': limit}
if tier != 'All':
    params['risk_tier'] = tier
if segment != 'All':
    params['segment_id'] = segment_names[segment]
if country != 'All':
    params['country'] = country

try:
    result = cached_get('/customers', **params)
except ApiError as error:
    ui.api_failed(error)
    st.stop()

rows = pd.DataFrame(result['customers'])
st.caption(f"{result['total']:,} customers match. Sorted by risk score, highest first.")
if rows.empty:
    st.stop()
columns = ['customer_id', 'churn_score', 'risk_tier', 'segment_name', 'country', 'age', 'tenure',
           'balance', 'products_number', 'active_member', 'preferred_channel']
columns += [c for c in ['priority', 'clv'] if c in rows]
st.dataframe(rows[columns], hide_index=True, use_container_width=True, height=420, column_config={
    'customer_id': st.column_config.NumberColumn('Customer ID', format='%d'),
    'churn_score': st.column_config.ProgressColumn('Risk score', min_value=0, max_value=1, format='%.2f'),
    'risk_tier': 'Risk tier', 'segment_name': 'Segment', 'country': 'Country', 'age': 'Age',
    'tenure': 'Tenure', 'balance': st.column_config.NumberColumn('Balance (EUR)', format='%,.0f'),
    'products_number': 'Products', 'active_member': st.column_config.CheckboxColumn('Active member'),
    'preferred_channel': 'Channel', 'priority': 'Priority',
    'clv': st.column_config.NumberColumn('CLV (EUR)', format='%,.0f'),
})
st.download_button('Download this list (CSV)', rows[columns].to_csv(index=False).encode('utf-8'),
                   file_name='customers_to_review.csv', mime='text/csv')
