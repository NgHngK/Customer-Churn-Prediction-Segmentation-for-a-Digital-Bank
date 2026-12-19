import pandas as pd
import streamlit as st

import ui
from api_client import ApiError, cached_get

ui.setup_page('Risk portfolio', 'All 10,000 customers scored by the deployed model, with value and '
                                 'retention priority from the Customer Intelligence module.')

try:
    summary = cached_get('/portfolio/summary')
except ApiError as error:
    ui.api_failed(error)
    st.stop()

tiers = summary['risk_tiers']
total = summary['customers']
book, campaign = summary['kpis']['all_customers'], summary['kpis']['high_priority_campaign']
c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.stat('Expected churners', f"{book['expected_churners']:,.0f}",
            f"{book['predicted_churn_rate']:.1%} predicted churn rate")
with c2:
    ui.stat('High risk', f"{tiers.get('High', 0):,}", f"{tiers.get('High', 0) / total:.1%} of {total:,} customers")
with c3:
    ui.stat('Value at risk', f"EUR {book['expected_value_loss'] / 1e6:,.2f}M",
            f"of EUR {book['total_clv'] / 1e6:,.1f}M total customer lifetime value")
with c4:
    ui.stat('High-priority customers', f"{campaign['campaign_customers']:,.0f}",
            'P1 or P2 where saving beats the cost')

st.write('')
st.markdown('#### Retention priority')
priorities = pd.DataFrame(summary['priority_summary']).set_index('priority').reindex(ui.PRIORITY_ORDER).reset_index()
priorities['action'] = priorities['priority'].map(cached_get('/model/info')['priorities'])
st.dataframe(priorities[['priority', 'customers', 'avg_churn_probability', 'avg_clv_potential',
                         'expected_value_loss', 'action']],
             hide_index=True, use_container_width=True, column_config={
                 'priority': 'Priority', 'customers': st.column_config.NumberColumn('Customers', format='localized'),
                 'avg_churn_probability': st.column_config.NumberColumn('Avg churn probability', format='percent'),
                 'avg_clv_potential': st.column_config.NumberColumn('Avg potential CLV (EUR)', format='%,.0f'),
                 'expected_value_loss': st.column_config.NumberColumn('Value at risk (EUR)', format='%,.0f'),
                 'action': 'Action'})
st.caption('Priority = risk tier (churn probability: High from 35%, Medium from 15%) x value tier '
           '(potential CLV: top 25% High, bottom 25% Low).')
st.markdown('#### Retention campaign: high-priority list against contacting everyone')
rows = [('Customers contacted', 'campaign_customers', '{:,.0f}'),
        ('Retention cost', 'retention_cost', 'EUR {:,.0f}'),
        ('Expected customers saved', 'expected_customers_saved', '{:,.0f}'),
        ('Expected value saved', 'expected_value_saved', 'EUR {:,.0f}'),
        ('Cost per saved customer', 'cost_per_saved_customer', 'EUR {:,.0f}'),
        ('Return on retention spend', 'campaign_roi', '{:.1f}x')]
table = pd.DataFrame({'Campaign': [r[0] for r in rows],
                      'High-priority only': [r[2].format(campaign[r[1]]) for r in rows],
                      'Every customer': [r[2].format(book[r[1]]) for r in rows]})
st.dataframe(table, hide_index=True, use_container_width=False)
st.caption('Expected outcome under the cost and save-rate assumptions of the Customer Intelligence module.')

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
segments = segments[['segment_name', 'customers', 'share', 'churn_rate', 'avg_churn_probability',
                     'avg_clv', 'share_of_value_loss', 'high_priority_customers',
                     'avg_monthly_tx_2025', 'avg_monthly_logins_2025', 'recency_days', 'balance', 'age']]
st.dataframe(segments, hide_index=True, use_container_width=True, column_config={
    'segment_name': 'Segment', 'customers': st.column_config.NumberColumn('Customers', format='localized'),
    'share': st.column_config.NumberColumn('Share', format='percent'),
    'churn_rate': st.column_config.NumberColumn('Churn rate in 2025 data', format='percent'),
    'avg_churn_probability': st.column_config.NumberColumn('Avg churn probability', format='percent'),
    'avg_clv': st.column_config.NumberColumn('Avg CLV (EUR)', format='%,.0f'),
    'share_of_value_loss': st.column_config.NumberColumn('Share of value at risk', format='percent'),
    'high_priority_customers': st.column_config.NumberColumn('High priority', format='localized'),
    'avg_monthly_tx_2025': st.column_config.NumberColumn('Transactions / month', format='%.1f'),
    'avg_monthly_logins_2025': st.column_config.NumberColumn('Logins / month', format='%.1f'),
    'recency_days': st.column_config.NumberColumn('Days since last tx', format='%.0f'),
    'balance': st.column_config.NumberColumn('Avg balance (EUR)', format='%,.0f'),
    'age': st.column_config.NumberColumn('Avg age', format='%.0f'),
})

for strategy in summary['strategies']:
    with st.expander(f"Retention strategy: {strategy['persona']}"):
        for key, title in [('objective', 'Objective'), ('strategy', 'Strategy'), ('offer', 'Offer'),
                           ('channel', 'Channel'), ('kpi', 'Success measure')]:
            if strategy.get(key):
                st.markdown(f'**{title}.** {strategy[key]}')

st.markdown('#### Customers to review')
segment_names = {s['segment_name']: int(s['segment_id']) for s in summary['segments']}
sorts = {'Retention priority rank': 'priority', 'Churn risk': 'risk', 'Value at risk': 'value_loss'}
f1, f2, f3, f4, f5 = st.columns(5)
priority = f1.selectbox('Priority', ['High-priority list'] + ui.PRIORITY_ORDER + ['All'])
tier = f2.selectbox('Risk tier', ['All', 'High', 'Medium', 'Low'])
segment = f3.selectbox('Segment', ['All'] + list(segment_names))
country = f4.selectbox('Country', ['All', 'France', 'Germany', 'Spain'])
sort = f5.selectbox('Sort by', list(sorts))
limit = 500

params = {'limit': limit, 'sort': sorts[sort]}
if priority == 'High-priority list':
    params['high_priority_only'] = True
elif priority != 'All':
    params['priority'] = priority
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
shown = min(result['total'], limit)
st.caption(f"{result['total']:,} customers match; the first {shown:,} are shown, sorted by {sort.lower()}.")
if rows.empty:
    st.stop()
columns = ['customer_id', 'priority', 'priority_rank', 'churn_probability', 'risk_tier', 'value_tier',
           'clv_potential', 'expected_value_loss', 'segment_name', 'country', 'age', 'balance',
           'products_number', 'active_member', 'recommended_action']
st.dataframe(rows[columns], hide_index=True, use_container_width=True, height=420, column_config={
    'customer_id': st.column_config.NumberColumn('Customer ID', format='%d'),
    'priority': 'Priority', 'priority_rank': st.column_config.NumberColumn('Rank', format='%d'),
    'churn_probability': st.column_config.ProgressColumn('Churn probability', min_value=0, max_value=1,
                                                         format='percent'),
    'risk_tier': 'Risk tier', 'value_tier': 'Value tier',
    'clv_potential': st.column_config.NumberColumn('Potential CLV (EUR)', format='%,.0f'),
    'expected_value_loss': st.column_config.NumberColumn('Value at risk (EUR)', format='%,.0f'),
    'segment_name': 'Segment', 'country': 'Country', 'age': 'Age',
    'balance': st.column_config.NumberColumn('Balance (EUR)', format='%,.0f'),
    'products_number': 'Products', 'active_member': st.column_config.CheckboxColumn('Active member'),
    'recommended_action': 'Recommended action',
})
st.download_button('Download this list (CSV)', rows[columns].to_csv(index=False).encode('utf-8'),
                   file_name='customers_to_review.csv', mime='text/csv')
