import streamlit as st

import ui
from api_client import cached_get

WORKLIST = 'views/worklist.py'
STEPS = [('strategy', 'Approach'), ('offer', 'Offer'), ('channel', 'Channel'), ('kpi', 'Success measure')]

summary = cached_get('/portfolio/summary')
actions = cached_get('/model/info')['priorities']
total = summary['customers']
everyone, campaign = summary['kpis']['all_customers'], summary['kpis']['high_priority_campaign']
priorities = {row['priority']: row for row in summary['priority_summary']}
net = campaign['expected_value_saved'] - campaign['retention_cost']

ui.page_header('Campaign & strategy', 'Who to contact, what to offer and what the campaign should return.')
with ui.hero('campaign'):
    ui.hero_text(
        f"Spend {ui.euro(campaign['retention_cost'])} to keep {ui.euro(campaign['expected_value_saved'])}",
        f"Contact the {campaign['campaign_customers']:,.0f} high-priority customers, whose value is worth more than "
        'the cost of keeping them.',
        [('Net gain after cost', ui.euro(net)),
         ('Customers expected to stay', f"{campaign['expected_customers_saved']:,.0f}"),
         ('Cost per customer kept', ui.euro(campaign['cost_per_saved_customer'])),
         ('Net return on spend', f"{campaign['campaign_roi']:.1f}x")])
    if st.button('Open the campaign list', type='primary', icon=':material/checklist:'):
        st.switch_page(WORKLIST, query_params={'priority': 'High-priority list'})

ui.section('Who to contact first')
with ui.grid('half-first'):
    columns = st.columns(2)
for column, name in zip(columns, ui.PRIORITY_ORDER[:2]):
    row = priorities.get(name)
    if row is None:
        continue
    with column, ui.card(f'priority-{name[:2].lower()}'):
        st.html(ui.badge(name))
        with st.container(height='stretch'):
            ui.steps([('Action', actions[name])], lead=True)
        ui.facts([('Customers', f"{row['customers']:,}"),
                  ('Average churn probability', f"{row['avg_churn_probability']:.0%}"),
                  ('Value at risk', ui.euro(row['expected_value_loss']))])
        if st.button('View customers', key=f'open-{name}'):
            st.switch_page(WORKLIST, query_params={'priority': name})

ui.section('Retention strategy by segment')
strategies = {s['segment_id']: s for s in summary['strategies']}
with ui.grid('half-strategy'):
    columns = st.columns(len(summary['segments']))
for column, segment in zip(columns, summary['segments']):
    strategy = strategies.get(segment['segment_id'], {})
    with column, ui.card(f"strategy-{segment['segment_id']}"):
        ui.heading(segment['segment_name'], f"{segment['customers']:,} customers, {segment['share']:.0%} of the bank")
        ui.goal('Objective', strategy.get('objective', 'No strategy defined'))
        with st.container(height='stretch'):
            ui.steps([(title, strategy[key]) for key, title in STEPS if strategy.get(key)])
        ui.facts([('Churn probability', f"{segment['avg_churn_probability']:.0%}"),
                  ('High priority', f"{segment['high_priority_customers']:,}"),
                  ('Lifetime value', ui.euro(segment['avg_clv'])),
                  ('Transactions a month', f"{segment['avg_monthly_tx_2025']:.1f}"),
                  ('Days since last use', f"{segment['recency_days']:.0f}"),
                  ('Share of value at risk', f"{segment['share_of_value_loss']:.0%}")])
        if st.button('View high-priority customers', key=f"open-segment-{segment['segment_id']}"):
            st.switch_page(WORKLIST, query_params={'priority': 'High-priority list', 'segment': segment['segment_name']})

ui.section('Why not contact everyone',
           f"The high-priority list needs {campaign['campaign_customers'] / total:.0%} of the contacts for "
           f"{campaign['expected_value_saved'] / everyone['expected_value_saved']:.0%} of the value. "
           'Cost and return are about the same, so the gain is staff time.')
with ui.card('comparison'):
    rows = [('Customers contacted', 'campaign_customers', '{:,.0f}'.format),
            ('Retention cost', 'retention_cost', ui.euro),
            ('Expected customers kept', 'expected_customers_saved', '{:,.0f}'.format),
            ('Expected value kept', 'expected_value_saved', ui.euro),
            ('Cost per customer kept', 'cost_per_saved_customer', ui.euro),
            ('Net return on spend', 'campaign_roi', '{:.1f}x'.format)]
    ui.table(['', 'High-priority list', 'Every customer'],
             [(name, ui.Markup(f'<b>{show(campaign[key])}</b>'), show(everyone[key])) for name, key, show in rows],
             numeric=(1, 2))
st.caption('Costs and save rates are planning assumptions from the Customer Intelligence module.')
