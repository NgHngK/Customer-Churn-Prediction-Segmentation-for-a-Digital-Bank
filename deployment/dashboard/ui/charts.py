from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .labels import label, month, value_text
from .theme import (AXIS, BAD, GRID, INK, INK_2, LOWERS, RAISES, RISK_ORDER, SERIES, SERIES_SOFT, STATUS, SURFACE,
                    WARN)


def _style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=0, r=10, t=10, b=4),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family='"Segoe UI", system-ui, sans-serif', size=13, color=INK), showlegend=False,
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont=dict(color=INK_2), zeroline=False, fixedrange=True,
                     automargin=True)
    fig.update_yaxes(gridcolor=GRID, tickfont=dict(color=INK_2), zeroline=False, fixedrange=True, automargin=True)
    return fig


def _legend(fig):
    entries = [(trace.name, trace.marker.color) for trace in fig.data if trace.name]
    if len(entries) > 1:
        st.html('<div class="rd-legend">' + ''.join(
            f'<span><i style="background:{color}"></i>{escape(name)}</span>' for name, color in entries) + '</div>')


def show(fig, key):
    _legend(fig)
    st.plotly_chart(fig, width='stretch', theme=None, key=key, config={'displayModeBar': False})


def risk_mix(groups):
    counts = pd.DataFrame(groups).T.reindex(columns=RISK_ORDER).fillna(0)
    shares = counts.div(counts.sum(axis=1), axis=0).sort_values('High')
    counts = counts.loc[shares.index]
    fig = go.Figure()
    for tier in RISK_ORDER:
        fig.add_bar(
            y=[name.replace(' Customers', '') for name in shares.index], x=shares[tier], name=f'{tier} risk',
            orientation='h', width=0.5, marker=dict(color=STATUS[tier], line=dict(color=SURFACE, width=2)),
            text=[f'{v:.0%}' for v in shares[tier]], textposition='inside', insidetextanchor='middle',
            textfont=dict(color=SURFACE if tier == 'High' else INK), textangle=0, customdata=counts[tier],
            hovertemplate='%{y}<br>' + tier + ' risk: %{x:.1%} (%{customdata:,.0f} customers)<extra></extra>')
    _style(fig, 30 + 50 * len(shares)).update_layout(
        barmode='stack', uniformtext=dict(minsize=11, mode='hide'))
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(ticksuffix='  ', tickfont=dict(color=INK))
    return fig


def drivers(factors):
    names = [f"{label(f['feature'])}: {value_text(f['feature'], f['value'])}" for f in factors]
    fig = go.Figure()
    for direction, color, legend in [('raises risk', RAISES, 'Raises risk'), ('lowers risk', LOWERS, 'Lowers risk')]:
        part = [(n, f['impact']) for n, f in zip(names, factors) if f['direction'] == direction]
        fig.add_bar(y=[p[0] for p in part], x=[p[1] for p in part], orientation='h', width=0.5, name=legend,
                    marker=dict(color=color, cornerradius=4),
                    hovertemplate='%{y}<br>' + legend + ' (%{x:+.2f})<extra></extra>')
    fig.add_vline(x=0, line_color=AXIS, line_width=1)
    _style(fig, 240)
    fig.update_yaxes(categoryorder='array', categoryarray=names[::-1], showgrid=False, ticksuffix='  ',
                     tickfont=dict(color=INK))
    fig.update_xaxes(visible=False)
    return fig


def _month_ticks(fig, batches):
    names = [month(b['batch']) for b in batches]
    years = [n.split()[1] for n in names]
    ticks = [n.split()[0] + (f'<br>{y}' if i == 0 or y != years[i - 1] else '')
             for i, (n, y) in enumerate(zip(names, years))]
    fig.update_xaxes(type='category', tickvals=names, ticktext=ticks, tickangle=0)


def performance(batches, limits):
    months = [month(b['batch']) for b in batches]
    fig = go.Figure()
    for (name, key), color in zip([('ROC-AUC', 'roc_auc'), ('Recall', 'recall'), ('PR-AUC', 'pr_auc')], SERIES):
        values = [b.get('performance', {}).get(key) for b in batches]
        fig.add_scatter(x=months, y=values, name=name, mode='lines+markers+text', line=dict(color=color, width=2),
                        marker=dict(size=8, color=color), text=[''] * (len(values) - 1) + [name],
                        textposition='middle right', textfont=dict(color=INK_2), cliponaxis=False,
                        hovertemplate='%{y:.3f}')
        if key in limits:
            fig.add_hline(y=limits[key], line_dash='dot', line_color=color, line_width=1.5)
    _style(fig, 300).update_layout(hovermode='x unified')
    fig.update_yaxes(range=[0.5, 1.0], tickformat='.1f')
    fig.update_layout(margin_r=64)
    _month_ticks(fig, batches)
    fig.update_xaxes(range=[-0.3, len(months) - 0.9])
    return fig


def drift_share(batches, thresholds):
    shares = [b['drift_share'] for b in batches]
    fig = go.Figure(go.Bar(
        x=[month(b['batch']) for b in batches], y=shares, width=0.45, marker=dict(color=SERIES[0], cornerradius=4),
        text=[f'{s:.0%}' for s in shares], textposition='outside', textfont=dict(color=INK_2),
        hovertemplate='%{x}: %{y:.0%} of inputs drifted<extra></extra>'))
    for name, key, color in [('Watch', 'drift_share_warning', WARN), ('Retrain', 'drift_share_retrain', BAD)]:
        fig.add_hline(y=thresholds[key], line_dash='dot', line_color=color, line_width=1.5,
                      annotation_text=f'{name} from {thresholds[key]:.0%}', annotation_position='top left',
                      annotation_font=dict(color=INK_2, size=12))
    _style(fig, 332)
    _month_ticks(fig, batches)
    fig.update_yaxes(tickformat='.0%', dtick=0.1, range=[0, max(0.38, max(shares) + 0.08)])
    return fig


def feature_shift(psi, threshold):
    top = pd.Series(psi).sort_values(ascending=False).head(8).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top.values, y=[label(n) for n in top.index], orientation='h', width=0.5,
        marker=dict(color=[BAD if v >= threshold else SERIES_SOFT for v in top.values], cornerradius=4),
        text=[f'{v:.2f}' if v >= threshold else '' for v in top.values], textposition='outside', textfont=dict(color=INK_2),
        hovertemplate='%{y}: PSI %{x:.3f}<extra></extra>'))
    fig.add_vline(x=threshold, line_dash='dot', line_color=INK_2, line_width=1.5)
    _style(fig, 300)
    fig.update_xaxes(visible=False, range=[0, max(threshold, top.max()) * 1.3])
    fig.update_yaxes(showgrid=False, ticksuffix='  ', tickfont=dict(color=INK))
    return fig
