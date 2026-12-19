"""Colors, labels and chart styling shared by all pages."""
import html

import plotly.graph_objects as go
import streamlit as st

INK = '#191919'
INK_2 = '#5f6368'
GRID = '#e7e7e7'
AXIS = '#c2c2c2'
ACCENT = '#1757ac'
SERIES = ['#257de0', '#f47230', '#00b894']  # categorical slots 1-3, fixed order

# Status colors always appear next to a text label
STATUS = {
    'Low': '#0aac23', 'Medium': '#fbb315', 'High': '#dc3c3d',
    'OK': '#0aac23', 'WARNING': '#fbb315', 'RETRAIN': '#dc3c3d', 'INSUFFICIENT_DATA': '#9aa0a6',
}
STATUS_TEXT = {'Low': '#006c10', 'Medium': '#8a5a00', 'High': '#a8282a',
               'OK': '#006c10', 'WARNING': '#8a5a00', 'RETRAIN': '#a8282a', 'INSUFFICIENT_DATA': INK_2}
# Retention priority from the Customer Intelligence module: only the two action tiers get a color
NEUTRAL = '#9aa0a6'
STATUS.update({'P1 - Save now': STATUS['High'], 'P2 - Save efficiently': STATUS['Medium'],
               'P3 - Nurture': NEUTRAL, 'P4 - Low touch': NEUTRAL})
STATUS_TEXT.update({'P1 - Save now': STATUS_TEXT['High'], 'P2 - Save efficiently': STATUS_TEXT['Medium'],
                    'P3 - Nurture': INK_2, 'P4 - Low touch': INK_2})
PRIORITY_ORDER = ['P1 - Save now', 'P2 - Save efficiently', 'P3 - Nurture', 'P4 - Low touch']
RAISES, LOWERS = '#dc3c3d', '#257de0'  # diverging poles for SHAP impact
TIER_ORDER = ['Low', 'Medium', 'High']

LABELS = {
    'credit_score': 'Credit score', 'country': 'Country', 'gender': 'Gender', 'age': 'Age',
    'tenure': 'Tenure (years)', 'balance': 'Balance (EUR)', 'products_number': 'Products held',
    'credit_card': 'Has credit card', 'active_member': 'Active member', 'estimated_salary': 'Estimated salary (EUR)',
    'preferred_channel': 'Preferred channel', 'recency_days': 'Days since last transaction',
    'active_months_2025': 'Active months in 2025', 'tx_count_12m': 'Transactions (12m)',
    'successful_tx_12m': 'Successful transactions (12m)', 'tx_amount_12m': 'Amount transacted (12m, EUR)',
    'avg_monthly_tx_2025': 'Transactions per month', 'avg_monthly_logins_2025': 'App logins per month',
    'mobile_tx_12m': 'Mobile transactions (12m)', 'atm_tx_12m': 'ATM transactions (12m)',
    'branch_tx_12m': 'Branch transactions (12m)', 'failed_tx_12m': 'Failed transactions (12m)',
    'net_cashflow_12m': 'Net cash flow (12m, EUR)', 'has_sufficient_trend_history': 'Has 3+ full months of history',
    'tx_trend_slope_12m': 'Transaction trend', 'login_trend_slope_12m': 'Login trend',
    'balance_trend_slope_12m': 'Balance trend', 'tx_cv_12m': 'Transaction volatility',
    'tx_q4_vs_q3_ratio': 'Q4 vs Q3 transactions', 'complaints_12m': 'Complaints (12m)',
    'unresolved_complaints_12m': 'Open complaints', 'avg_resolution_days': 'Days to resolve complaints',
    'avg_pending_days': 'Days complaints pending', 'avg_csat_score': 'Complaint satisfaction (1-5)',
    'mobile_tx_share': 'Mobile share of transactions', 'failed_tx_rate': 'Failed transaction rate',
    'avg_monthly_amount_2025': 'Amount per month (EUR)', 'avg_monthly_complaints': 'Complaints per month',
    'age_group': 'Age group', 'product_group': 'Product group', 'balance_to_income': 'Balance to income',
    'inactive_50_plus': 'Inactive and aged 50+', 'is_dormant': 'Dormant (60+ days)',
    'avg_payment': 'Average payment (EUR)', 'churn_score': 'Raw model score',
    'churn_probability': 'Churn probability',
}


def label(name):
    return LABELS.get(name, name.replace('_', ' ').capitalize())


def setup_page(title, subtitle=None):
    st.markdown(f'## {title}')
    if subtitle:
        st.caption(subtitle)


def badge(text, key=None):
    """Status pill: colored dot plus text, never color alone."""
    key = key or text
    color, ink = STATUS.get(key, INK_2), STATUS_TEXT.get(key, INK)
    return (f'<span style="display:inline-flex;align-items:center;gap:6px;padding:2px 10px;'
            f'border:1px solid {color};border-radius:999px;color:{ink};font-weight:600;font-size:0.85rem">'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{color}"></span>'
            f'{html.escape(str(text))}</span>')


def stat(label_text, value, note=None, pill=None):
    """Stat tile: small label, large value, optional note."""
    size = '1.6rem' if len(str(value)) <= 12 else '1.1rem'
    value_html = badge(value, pill) if pill else (
        f'<div style="font-size:{size};font-weight:600;color:{INK};line-height:1.3">{html.escape(str(value))}</div>')
    note_html = f'<div style="color:{INK_2};font-size:0.8rem;margin-top:2px">{html.escape(note)}</div>' if note else ''
    st.markdown(
        f'<div style="border:1px solid #e3e5e8;border-radius:6px;padding:12px 14px;background:#fff;min-height:112px">'
        f'<div style="color:{INK_2};font-size:0.8rem;margin-bottom:6px">{html.escape(label_text)}</div>'
        f'{value_html}{note_html}</div>', unsafe_allow_html=True)


def style_figure(fig, height=320, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=30, t=36, b=10),
        paper_bgcolor='#ffffff', plot_bgcolor='#ffffff',
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', size=12, color=INK),
        showlegend=legend,
        legend=dict(orientation='h', yanchor='bottom', y=1.0, x=0, traceorder='normal', font=dict(color=INK_2)),
        hoverlabel=dict(bgcolor='#ffffff', bordercolor=AXIS, font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont=dict(color=INK_2), zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK_2), zeroline=False)
    return fig


def chart_title(text):
    st.markdown(f'<div style="font-weight:600;padding-bottom:10px;line-height:1.5">{html.escape(text)}</div>',
                unsafe_allow_html=True)


def show_figure(fig):
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})


def euro(value):
    return f'EUR {value:,.0f}'


def field(label_text, value):
    """Small label above a value, for detail panels."""
    st.markdown(f'<div style="color:{INK_2};font-size:0.8rem">{html.escape(label_text)}</div>'
                f'<div style="margin-bottom:10px">{value}</div>', unsafe_allow_html=True)


def api_failed(error):
    st.error(f'{error}')
    st.caption('If the service was idle it may be starting up. Wait a moment and reload the page.')


__all__ = ['go']
