import pandas as pd
import streamlit as st

import ui
from api_client import PUBLIC_API_URL, ApiError, cached_get, get

ui.setup_page('Model monitoring', 'Data drift, prediction drift and model performance against the training '
                                  'data, with the rules that trigger retraining.')

try:
    summary = cached_get('/monitoring/summary')
except ApiError as error:
    ui.api_failed(error)
    st.stop()

t = summary['thresholds']
base = summary['baseline_metrics']
batches = summary['batches']
latest = batches[-1]

st.info('2026 batches are simulated: test customers changed by business scenarios (competitor launch, app outage, '
        'deposit rate war). Labels for a month arrive after the quarter ends, so performance checks lag drift checks.')

# ------------------------------------------------------------------ status
c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.stat(f"Status, {latest['batch']}", latest['status'], latest['scenario'], pill=latest['status'])
with c2:
    perf = latest.get('performance', {})
    ui.stat('ROC-AUC, latest month', f"{perf.get('roc_auc', float('nan')):.3f}",
            f"Baseline {base['roc_auc']:.3f}; retrain below {base['roc_auc'] - t['roc_auc_drop_retrain']:.3f}")
with c3:
    ui.stat('Recall, latest month', f"{perf.get('recall', float('nan')):.3f}",
            f"Baseline {base['recall']:.3f}; retrain below {t['recall_min']:.2f}")
with c4:
    ui.stat('Features drifted, latest month', f"{latest['drift_share']:.0%}",
            f"Warning at {t['drift_share_warning']:.0%}, retrain at {t['drift_share_retrain']:.0%}")

st.write('')
table = pd.DataFrame([{
    'Month': b['batch'], 'Scenario': b['scenario'], 'Status': b['status'],
    'Features drifted': b['drift_share'], 'Score PSI': b['score_psi'],
    'ROC-AUC': b.get('performance', {}).get('roc_auc'), 'Recall': b.get('performance', {}).get('recall'),
    'Predicted churn rate': b['predicted_churn_rate'], 'Actual churn rate': b.get('actual_churn_rate'),
} for b in batches])


def color_status(value):
    return f"color: {ui.STATUS_TEXT.get(value, ui.INK)}; font-weight: 600"


styled = table.style.map(color_status, subset=['Status']).format({
    'Features drifted': '{:.0%}', 'Score PSI': '{:.3f}', 'ROC-AUC': '{:.3f}', 'Recall': '{:.3f}',
    'Predicted churn rate': '{:.1%}', 'Actual churn rate': '{:.1%}'})
st.dataframe(styled, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ charts
left, right = st.columns(2, gap='large')
months = [b['batch'] for b in batches]
with left:
    ui.chart_title('Model performance by month')
    fig = ui.go.Figure()
    for name, key, color in [('ROC-AUC', 'roc_auc', ui.SERIES[0]), ('Recall', 'recall', ui.SERIES[1]),
                             ('PR-AUC', 'pr_auc', ui.SERIES[2])]:
        values = [b.get('performance', {}).get(key) for b in batches]
        fig.add_scatter(x=months, y=values, name=name, mode='lines+markers+text',
                        line=dict(color=color, width=2), marker=dict(size=8, color=color),
                        text=[''] * (len(values) - 1) + [name], textposition='middle right',
                        textfont=dict(color=ui.INK_2),
                        hovertemplate=name + ' %{y:.3f}<extra>%{x}</extra>')
    fig.add_hline(y=base['roc_auc'] - t['roc_auc_drop_retrain'], line_dash='dot', line_color=ui.SERIES[0], line_width=1)
    fig.add_hline(y=t['recall_min'], line_dash='dot', line_color=ui.SERIES[1], line_width=1)
    ui.style_figure(fig, height=320)
    fig.update_yaxes(range=[0.5, 1.0])
    fig.update_xaxes(type='category', range=[-0.3, len(months) + 0.2])
    ui.show_figure(fig)
    st.caption(f"Dotted lines are retrain limits: ROC-AUC {base['roc_auc'] - t['roc_auc_drop_retrain']:.3f} (blue) "
               f"and recall {t['recall_min']:.2f} (orange).")

with right:
    ui.chart_title(f"Share of features with PSI ≥ {t['feature_psi_threshold']}")
    fig = ui.go.Figure(ui.go.Bar(
        x=months, y=[b['drift_share'] for b in batches], width=0.45,
        marker=dict(color=ui.SERIES[0], cornerradius=4),
        hovertemplate='%{x}: %{y:.0%} of features drifted<extra></extra>'))
    fig.add_hline(y=t['drift_share_warning'], line_dash='dot', line_color=ui.STATUS['WARNING'], line_width=1,
                  annotation_text='Warning', annotation_position='top left', annotation_font=dict(color=ui.INK_2, size=11))
    fig.add_hline(y=t['drift_share_retrain'], line_dash='dot', line_color=ui.STATUS['RETRAIN'], line_width=1,
                  annotation_text='Retrain', annotation_position='top left', annotation_font=dict(color=ui.INK_2, size=11))
    ui.style_figure(fig, height=320, legend=False)
    fig.update_xaxes(type='category')
    fig.update_yaxes(tickformat='.0%', range=[0, max(0.4, max(b['drift_share'] for b in batches) + 0.05)])
    ui.show_figure(fig)

# ----------------------------------------------------------- month detail
st.markdown('#### Month detail')
choice = st.selectbox('Month', months, index=len(months) - 1,
                      format_func=lambda m: f"{m} · {next(b['scenario'] for b in batches if b['batch'] == m)}")
batch = next(b for b in batches if b['batch'] == choice)
st.markdown(ui.badge(batch['status']) + f"&nbsp;&nbsp;{batch['description']}", unsafe_allow_html=True)
st.write('')

left, right = st.columns([2, 3], gap='large')
with left:
    st.markdown('**Why**')
    if batch['reasons']:
        for reason in batch['reasons']:
            st.markdown(ui.badge(reason['level']) + f"&nbsp; {reason['reason']}", unsafe_allow_html=True)
    else:
        st.markdown('All checks are within limits.')
    st.write('')
    st.link_button('Open the Evidently report', f"{PUBLIC_API_URL}/monitoring/reports/{batch['batch']}")
    st.caption('Full drift and classification report, about 6 MB.')
with right:
    ui.chart_title('Largest feature shifts (PSI)')
    psi = pd.Series(batch['feature_psi']).head(10).iloc[::-1]
    fig = ui.go.Figure(ui.go.Bar(
        x=psi.values, y=[ui.label(n) for n in psi.index], orientation='h', width=0.5,
        marker=dict(color=[ui.STATUS['RETRAIN'] if v >= t['feature_psi_threshold'] else '#9dc8f7' for v in psi.values],
                    cornerradius=4),
        hovertemplate='%{y}: PSI %{x:.3f}<extra></extra>'))
    fig.add_vline(x=t['feature_psi_threshold'], line_dash='dot', line_color=ui.INK_2, line_width=1)
    ui.style_figure(fig, height=330, legend=False)
    fig.update_xaxes(showgrid=True, gridcolor=ui.GRID)
    fig.update_yaxes(showgrid=False)
    ui.show_figure(fig)
    sparse = ', '.join(ui.label(f) for f in batch.get('sparse_features', []))
    st.caption(f"Dotted line: drift threshold PSI {t['feature_psi_threshold']}. Red bars are above it. "
               f'Mostly empty fields are checked by missing rate instead: {sparse}.')

# ------------------------------------------------------------ live drift
st.markdown('#### Live requests')
st.caption(f"Drift of the last {t['live_window']} predictions sent to the API, compared with the training data. "
           f"Needs at least {t['live_min_requests']} requests. Below {t['psi_min_rows']} requests, statistical tests "
           f"(KS, chi-square, p < {t['small_sample_p_value']}) replace PSI, which is unreliable on small samples. "
           'Labels are not known yet, so only drift is checked.')
if st.button('Check live drift'):
    try:
        live = get('/monitoring/live')
    except ApiError as error:
        st.warning(str(error))
    else:
        if live['status'] == 'INSUFFICIENT_DATA':
            st.markdown(ui.badge('Not enough data', 'INSUFFICIENT_DATA') + f"&nbsp; {live['message']} "
                        f"Logged so far: {live['requests']}.", unsafe_allow_html=True)
        else:
            st.markdown(ui.badge(live['status']) + f"&nbsp; {live['requests']} requests, "
                        f"{live['drift_share']:.0%} of features drifted ({live['drift_rule']})",
                        unsafe_allow_html=True)
            for reason in live['reasons']:
                st.markdown(f"- {reason['reason']}")
            st.link_button('Open the live Evidently report', f'{PUBLIC_API_URL}/monitoring/live?report=true')

# ------------------------------------------------------- retraining policy
with st.expander('Retraining policy'):
    policy = pd.DataFrame([
        ('Feature drift', f"PSI ≥ {t['feature_psi_threshold']} on {t['drift_share_warning']:.0%} of features",
         f"PSI ≥ {t['feature_psi_threshold']} on {t['drift_share_retrain']:.0%} of features"),
        ('Key feature drift', f"Any of the {t['key_features_count']} most important features drifts", '—'),
        ('Prediction drift', f"Score PSI ≥ {t['score_psi_warning']}", f"Score PSI ≥ {t['score_psi_retrain']}"),
        ('ROC-AUC', f"{t['roc_auc_drop_warning']} below baseline", f"{t['roc_auc_drop_retrain']} below baseline"),
        ('PR-AUC', '—', f"{t['pr_auc_drop_retrain']} below baseline"),
        ('Recall', '—', f"Below {t['recall_min']}"),
        ('Missing values', f"Rate rises by {t['missing_rate_increase_warning']:.0%}", '—'),
    ], columns=['Check', 'Warning', 'Retrain'])
    st.dataframe(policy, hide_index=True, use_container_width=True)
    st.caption(f"Baseline: test-set metrics of the deployed model (ROC-AUC {base['roc_auc']:.3f}, "
               f"PR-AUC {base['pr_auc']:.3f}, recall {base['recall']:.3f}). Reference data: {summary['reference']}. "
               'RETRAIN means: retrain on recent labeled data, compare with the current model on the same test set, '
               'and replace it only if it is better.')
