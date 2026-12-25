import math

import pandas as pd
import streamlit as st

import ui
from api_client import cached_get, get

PAGE_SIZE = 100
EXPORT_SIZE = 500
HIGH_PRIORITY = 'High-priority list'
SORTS = {'Retention priority': 'priority', 'Churn probability': 'risk', 'Value at risk': 'value_loss'}

ui.page_header('Worklist', 'Customers to contact, most important first. Click a row to open the customer.')

segments = {s['segment_name']: int(s['segment_id']) for s in cached_get('/portfolio/summary')['segments']}



def clear_filters():
    st.session_state.update(priority=HIGH_PRIORITY, risk='All', segment='All', country='All')


with ui.card('filters'):
    with ui.grid('filters'):
        f1, f2, f3, f4, f5 = st.columns(5)
    priority = f1.selectbox('Priority', [HIGH_PRIORITY, *ui.PRIORITY_ORDER, 'All'], key='priority', bind='query-params')
    risk = f2.selectbox('Risk', ['All', *ui.RISK_ORDER], key='risk', bind='query-params')
    segment = f3.selectbox('Segment', ['All', *segments], key='segment', bind='query-params')
    country = f4.selectbox('Country', ['All', 'France', 'Germany', 'Spain'], key='country', bind='query-params')
    sort = f5.selectbox('Sort by', list(SORTS), key='sort', bind='query-params')

chosen = {'priority': priority, 'risk': risk, 'segment': segment, 'country': country, 'sort': sort}
params = {'sort': SORTS[sort]}
if priority == HIGH_PRIORITY:
    params['high_priority_only'] = True
elif priority != 'All':
    params['priority'] = priority
if risk != 'All':
    params['risk_tier'] = risk
if segment != 'All':
    params['segment_id'] = segments[segment]
if country != 'All':
    params['country'] = country

if st.session_state.get('worklist_filters') != chosen:
    st.session_state['worklist_filters'] = chosen
    st.session_state['worklist_page'] = 1
page = st.session_state.setdefault('worklist_page', 1)

result = cached_get('/customers', limit=PAGE_SIZE, offset=(page - 1) * PAGE_SIZE, **params)
total = result['total']
if not total:
    with ui.card('empty'):
        ui.heading('No customers match these filters', 'Clear the filters to return to the high-priority list.')
        st.button('Clear filters', type='primary', on_click=clear_filters)
    st.stop()


if priority in ui.PRIORITY_ORDER:
    with ui.hero('playbook'):
        ui.steps([(f'What to do for {priority}', cached_get('/model/info')['priorities'][priority])], lead=True)


def export():
    rows = []
    while len(rows) < total:
        part = get('/customers', limit=EXPORT_SIZE, offset=len(rows), **params)['customers']
        if not part:
            break
        rows.extend(part)
    return pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig')


rows = pd.DataFrame(result['customers'])
first = (page - 1) * PAGE_SIZE + 1
with st.container(horizontal=True, vertical_alignment='center'):
    st.markdown(f'**{total:,} customers** · showing {first:,} to {first + len(rows) - 1:,}', width='content')
    st.download_button('Download all (CSV)', export, file_name='retention_worklist.csv', mime='text/csv',
                       icon=':material/download:', on_click='ignore')
    if (priority, risk, segment, country) != (HIGH_PRIORITY, 'All', 'All', 'All'):
        st.button('Clear filters', type='tertiary', icon=':material/close:', on_click=clear_filters)

shown = rows.assign(churn_probability=rows['churn_probability'] * 100,
                    segment_name=rows['segment_name'].str.replace(' Customers', ''))
event = st.dataframe(
    shown, hide_index=True, width='stretch', height=560, row_height=38, on_select='rerun',
    selection_mode=['single-row', 'single-cell'], key=f'worklist-{page}',
    column_order=['priority_rank', 'customer_id', 'priority', 'churn_probability', 'expected_value_loss',
                  'expected_net_benefit', 'segment_name', 'country', 'age'],
    column_config={
        'priority_rank': st.column_config.NumberColumn('Rank', format='%d', width=50),
        'customer_id': st.column_config.NumberColumn('Customer', format='%d', width=85),
        'priority': st.column_config.TextColumn('Priority', width=140),
        'churn_probability': st.column_config.ProgressColumn('Churn probability', min_value=0, max_value=100,
                                                             format='%.0f%%', width=150),
        'expected_value_loss': st.column_config.NumberColumn('Value at risk', format='€%,.0f', width=100),
        'expected_net_benefit': st.column_config.NumberColumn('Net benefit', format='€%,.0f', width=95),
        'segment_name': st.column_config.TextColumn('Segment', width=135),
        'country': st.column_config.TextColumn('Country', width=80),
        'age': st.column_config.NumberColumn('Age', width=50),
    })

picked = event.selection.rows or [cell[0] for cell in event.selection.cells]
if picked:
    st.session_state['queue'] = [int(i) for i in rows['customer_id']]
    st.switch_page('views/customer.py', query_params={'id': str(int(rows['customer_id'].iloc[picked[0]]))})

pages = math.ceil(total / PAGE_SIZE)


def go_to(step):
    st.session_state['worklist_page'] += step


if pages > 1:
    with st.container(horizontal=True, vertical_alignment='center', horizontal_alignment='center'):
        st.button('Previous', icon=':material/chevron_left:', disabled=page == 1, on_click=go_to, args=(-1,))
        st.markdown(f'Page {page} of {pages}', width='content')
        st.button('Next', icon=':material/chevron_right:', icon_position='right', disabled=page == pages,
                  on_click=go_to, args=(1,))
st.caption('Net benefit is the value a retention offer is expected to save, minus its cost.')
