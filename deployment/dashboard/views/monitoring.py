import streamlit as st

import ui
from api_client import PUBLIC_API_URL, ApiError, cached_get, get

HEADLINES = {'OK': 'The model is healthy', 'WARNING': 'The model needs watching', 'RETRAIN': 'The model should be retrained'}


def readable(reason):
    prefix, separator, names = reason.partition(': ')
    if separator and prefix.startswith('Drift in key model features'):
        reason = prefix + ': ' + ', '.join(ui.label(n.strip()) for n in names.split(','))
    return reason.replace('>=', '≥')


def status_badge(status):
    return ui.badge(ui.STATUS_WORDS[status], status)


def number(value, pattern):
    return '—' if value is None else pattern.format(value)


summary = cached_get('/monitoring/summary')
limits, base, batches = summary['thresholds'], summary['baseline_metrics'], summary['batches']
latest = batches[-1]
performance = latest.get('performance', {})
roc_limit = base['roc_auc'] - limits['roc_auc_drop_retrain']

ui.page_header('Monitoring', 'Monthly checks of the churn model against its training data. The 2026 months are simulated scenarios.')
ui.callout(f"{HEADLINES[latest['status']]} ({ui.month(latest['batch'])})", latest['status'],
           f"{latest['scenario']}. {latest['description']}", [readable(r['reason']) for r in latest['reasons'] if r['level'] == latest['status']])


def limit_flag(value, limit):
    return ('RETRAIN', 'Below limit') if value is not None and value < limit else ('OK', 'Within limit')


drift = latest['drift_share']
drift_status = ('RETRAIN' if drift >= limits['drift_share_retrain'] else
                'WARNING' if drift >= limits['drift_share_warning'] else 'OK')
ui.kpis([
    ('ROC-AUC', number(performance.get('roc_auc'), '{:.3f}'), f"Limit {roc_limit:.3f}, {base['roc_auc']:.3f} at launch",
     limit_flag(performance.get('roc_auc'), roc_limit)),
    ('Recall', number(performance.get('recall'), '{:.3f}'),
     f"Limit {limits['recall_min']:.2f}, {base['recall']:.3f} at launch",
     limit_flag(performance.get('recall'), limits['recall_min'])),
    ('Inputs drifted', f'{drift:.0%}',
     f"Watch at {limits['drift_share_warning']:.0%}, retrain at {limits['drift_share_retrain']:.0%}",
     (drift_status, ui.STATUS_WORDS[drift_status])),
    ('Predicted churn', f"{latest['predicted_churn_rate']:.1%}",
     f"Actual {number(latest.get('actual_churn_rate'), '{:.1%}')}, raw score at 0.5"),
])

with ui.grid('half-charts'):
    left, right = st.columns(2)
with left, ui.card('performance'):
    ui.heading('Model quality by month', f"Dotted lines are the retrain limits: ROC-AUC {roc_limit:.3f} and recall {limits['recall_min']:.2f}.")
    ui.charts.show(ui.charts.performance(batches, {'roc_auc': roc_limit, 'recall': limits['recall_min']}), 'performance')
with right, ui.card('drift'):
    ui.heading('Inputs that drifted by month',
               f"Share of inputs with a population stability index (PSI) of {limits['feature_psi_threshold']} or more.")
    ui.charts.show(ui.charts.drift_share(batches, limits), 'drift')

ui.section('All months')
with ui.card('months'):
    ui.table(['Month', 'Scenario', 'Status', 'Inputs drifted', 'Score PSI', 'ROC-AUC', 'Recall', 'Predicted churn', 'Actual churn'],
             [(ui.month(b['batch']), b['scenario'], status_badge(b['status']), f"{b['drift_share']:.0%}",
               f"{b['score_psi']:.3f}", number(b.get('performance', {}).get('roc_auc'), '{:.3f}'),
               number(b.get('performance', {}).get('recall'), '{:.3f}'), f"{b['predicted_churn_rate']:.1%}",
               number(b.get('actual_churn_rate'), '{:.1%}')) for b in batches], numeric=range(3, 9))

ui.section('Month detail')
by_month = {b['batch']: b for b in batches}


@st.fragment
def month_detail():
    choice = st.segmented_control('Month', list(by_month), default=latest['batch'], required=True, format_func=ui.month,
                                  label_visibility='collapsed')
    batch = by_month[choice]
    with ui.grid('half-month'):
        left, right = st.columns(2)
    with left, ui.card('findings'):
        st.html(status_badge(batch['status']))
        ui.heading(batch['scenario'], batch['description'])
        if batch['reasons']:
            ui.table(['Level', 'Finding'], [(status_badge(r['level']), readable(r['reason'])) for r in batch['reasons']])
        else:
            st.markdown('All checks are within limits.')
        st.link_button('Open full report', f"{PUBLIC_API_URL}/monitoring/reports/{batch['batch']}", icon=':material/open_in_new:')
    with right, ui.card('shift'):
        ui.heading('Largest input shifts (PSI)', f"Red bars are over the limit of {limits['feature_psi_threshold']}, the dotted line.")
        ui.charts.show(ui.charts.feature_shift(batch['feature_psi'], limits['feature_psi_threshold']), 'shift')


@st.fragment
def live_traffic():
    with ui.card('live'):
        if st.button('Check live drift', icon=':material/refresh:'):
            with st.spinner('Checking recent requests'):
                try:
                    live = get('/monitoring/live')
                except ApiError as error:
                    st.warning(str(error))
                    live = None
            if live and live['status'] == 'INSUFFICIENT_DATA':
                ui.callout('Not enough requests yet', live['status'],
                           f"{live['requests']} of {live['required']} needed. Score a file to add requests.")
            elif live:
                ui.callout(ui.STATUS_WORDS[live['status']], live['status'],
                           f"{live['drift_share']:.0%} of inputs drifted across {live['requests']} requests.",
                           [readable(r['reason']) for r in live['reasons']])
                st.link_button('Open full report', f'{PUBLIC_API_URL}/monitoring/live?report=true', icon=':material/open_in_new:')
        else:
            st.caption('This check takes a few seconds.')


month_detail()
ui.section('Live traffic', f"Compares the last {limits['live_window']} scored customers with the training data.")
live_traffic()

with st.expander('Retraining policy'):
    psi = f"PSI ≥ {limits['feature_psi_threshold']}"
    ui.table(['Check', 'Watch', 'Retrain'], [
        ('Input drift', f"{psi} on {limits['drift_share_warning']:.0%} of inputs", f"{psi} on {limits['drift_share_retrain']:.0%} of inputs"),
        ('Key input drift', f"Any of the {limits['key_features_count']} most important inputs drifts", '—'),
        ('Score drift', f"Score PSI ≥ {limits['score_psi_warning']}", f"Score PSI ≥ {limits['score_psi_retrain']}"),
        ('ROC-AUC', f"{limits['roc_auc_drop_warning']} below launch", f"{limits['roc_auc_drop_retrain']} below launch"),
        ('PR-AUC', '—', f"{limits['pr_auc_drop_retrain']} below launch"),
        ('Recall', '—', f"Below {limits['recall_min']}"),
        ('Missing values', f"Rate rises by {limits['missing_rate_increase_warning']:.0%}", '—'),
        ('Small samples', f"Below {limits['psi_min_rows']} rows: KS and chi-square tests, p < {limits['small_sample_p_value']}", 'Not used'),
    ])
    st.markdown('When a check reaches Retrain, a new model is trained on recent labelled data. It replaces the current '
                'model only if it scores better on the same test set. Quality checks run once the churn labels for the '
                f"month are known. Reference data: {summary['reference']}.")
