import streamlit as st

import ui
from api_client import cached_get

WORKLIST = 'views/worklist.py'
CAMPAIGN = 'views/campaign.py'
HIGH_PRIORITY = 'High-priority list'

summary = cached_get('/portfolio/summary')
actions = cached_get('/model/info')['priorities']
total = summary['customers']
high = summary['risk_tiers'].get('High', 0)
book, campaign = summary['kpis']['all_customers'], summary['kpis']['high_priority_campaign']
priorities = {row['priority']: row for row in summary['priority_summary']}
at_risk = book['expected_value_loss']

ui.page_header('Overview', f'Churn risk and customer value across {total:,} customers.')
with ui.hero('campaign'):
    ui.hero_text(
        f"Contact {campaign['campaign_customers']:,.0f} customers to keep {ui.euro(campaign['expected_value_saved'])}",
        f"The recommended campaign reaches {campaign['campaign_customers'] / total:.0%} of customers and keeps "
        f"{campaign['expected_value_saved'] / book['expected_value_saved']:.0%} of the value that contacting everyone would.",
        [('Campaign cost', ui.euro(campaign['retention_cost'])),
         ('Customers expected to stay', f"{campaign['expected_customers_saved']:,.0f}"),
         ('Net return on spend', f"{campaign['campaign_roi']:.1f}x")])
    with st.container(horizontal=True):
        if st.button('Open the campaign list', type='primary', icon=':material/checklist:'):
            st.switch_page(WORKLIST, query_params={'priority': HIGH_PRIORITY})
        if st.button('See campaign and strategy', icon=':material/campaign:'):
            st.switch_page(CAMPAIGN)

ui.kpis([
    ('Value at risk', ui.euro(at_risk), f"{at_risk / book['total_clv']:.0%} of {ui.euro(book['total_clv'])} lifetime value", ('High', None)),
    ('Expected churners', f"{book['expected_churners']:,.0f}", f"{book['predicted_churn_rate']:.1%} of customers"),
    ('High-risk customers', f'{high:,}', f'{high / total:.1%} of customers'),
    ('Average lifetime value', ui.euro(book['avg_clv']), 'per customer, over five years'),
])

act_now = [priorities[p] for p in ui.PRIORITY_ORDER[:2] if p in priorities]
people = sum(row['customers'] for row in act_now)
value = sum(row['expected_value_loss'] for row in act_now)
ui.section('Where to act', f'P1 and P2 are {people / total:.0%} of customers and {value / at_risk:.0%} of the value at risk.')
with ui.grid('priorities'):
    columns = st.columns(4)
for column, name in zip(columns, ui.PRIORITY_ORDER):
    row = priorities.get(name)
    if row is None:
        continue
    with column, ui.card(f'priority-{name[:2].lower()}'):
        st.html(ui.badge(name) + f'<div class="rd-value" style="margin-top:10px">{row["customers"]:,}</div>'
                f'<p class="rd-note">{row["avg_churn_probability"]:.0%} average churn probability</p>'
                + ui.meter('Share of customers', row['customers'] / total)
                + ui.meter('Share of value at risk', row['expected_value_loss'] / at_risk))
        with st.container(height='stretch'):
            ui.steps([('Action', actions[name])])
        if st.button('View customers', key=f'open-{name}', width='stretch',
                     type='primary' if name == ui.PRIORITY_ORDER[0] else 'secondary'):
            st.switch_page(WORKLIST, query_params={'priority': name})

ui.section('Strategy by segment')
strategies = {s['segment_id']: s for s in summary['strategies']}
with ui.grid('half-strategy'):
    columns = st.columns(len(summary['segments']))
for column, segment in zip(columns, summary['segments']):
    strategy = strategies.get(segment['segment_id'], {})
    with column, ui.card(f"strategy-{segment['segment_id']}"):
        ui.heading(segment['segment_name'],
                   f"{segment['customers']:,} customers, {segment['avg_churn_probability']:.0%} average churn "
                   f"probability, {segment['share_of_value_loss']:.0%} of the value at risk")
        with st.container(height='stretch'):
            ui.goal('Objective', strategy.get('objective', 'No strategy defined'))
        if st.button('See the full strategy', key=f"strategy-{segment['segment_id']}"):
            st.switch_page(CAMPAIGN)

ui.section('Who is at risk')
with ui.grid('half-risk'):
    left, right = st.columns(2)
with left, ui.card('segment-mix'):
    ui.heading('Risk by segment')
    ui.charts.show(ui.charts.risk_mix(summary['risk_by_segment']), 'segment-mix')
with right, ui.card('country-mix'):
    ui.heading('Risk by country')
    ui.charts.show(ui.charts.risk_mix(summary['risk_by_country']), 'country-mix')
