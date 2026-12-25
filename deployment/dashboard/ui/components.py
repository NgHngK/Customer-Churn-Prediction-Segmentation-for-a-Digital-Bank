from html import escape

import streamlit as st

from .theme import BAD, CSS, GOOD, INK_2, NEUTRAL, RISK_LIMITS, STATUS, STATUS_FILL, STATUS_TEXT, WARN


class Markup(str):
    pass


def _html(value):
    return value if isinstance(value, Markup) else escape(str(value))


def apply_theme():
    st.html(CSS)


def page_header(title, subtitle):
    st.html(f'<h1 class="rd-title">{_html(title)}</h1><p class="rd-subtitle">{_html(subtitle)}</p>')


def section(title, note=None):
    st.html(f'<h2 class="rd-section">{_html(title)}</h2>' + (f'<p class="rd-note">{_html(note)}</p>' if note else ''))


def heading(title, note=None):
    st.html(f'<h3 class="rd-heading">{_html(title)}</h3>' + (f'<p class="rd-note">{_html(note)}</p>' if note else ''))


def card(name):
    return st.container(key=f'card-{name}', height='stretch')


def hero(name):
    return st.container(key=f'hero-{name}', height='stretch')


def hero_text(title, body, stats=()):
    numbers = ''.join(f'<div><b>{_html(value)}</b><span>{_html(name)}</span></div>' for name, value in stats)
    st.html(f'<h2 class="rd-hero-title">{_html(title)}</h2><p class="rd-hero-body">{_html(body)}</p>'
            + (f'<div class="rd-hero-stats">{numbers}</div>' if numbers else ''))


def goal(name, text):
    st.html(f'<div class="rd-goal"><p class="rd-label">{_html(name)}</p><p>{_html(text)}</p></div>')


def badge(text, status=None):
    color = STATUS.get(status or text, NEUTRAL)
    return Markup(f'<span class="rd-badge" style="background:{STATUS_FILL[color]};color:{STATUS_TEXT[color]}">'
                  f'<i style="background:{color}"></i>{_html(text)}</span>')


def grid(name):
    return st.container(key=f'grid-{name}')


def kpis(items):
    tiles = []
    for name, value, note, *flag in items:
        status, words = flag[0] if flag else (None, None)
        tone = {BAD: ' alert', WARN: ' watch'}.get(STATUS.get(status), '')
        size = ' text' if isinstance(value, Markup) or len(str(value)) > 12 else ''
        tiles.append(f'<div class="rd-kpi{tone}"><div class="top"><p class="rd-label">{_html(name)}</p>'
                     f'{badge(words, status) if words else ""}</div>'
                     f'<div class="rd-value{size}">{_html(value)}</div><div class="rd-note">{_html(note)}</div></div>')
    st.html(f'<div class="rd-kpi-box"><div class="rd-kpis{" four" if len(tiles) == 4 else ""}">{"".join(tiles)}</div></div>')


def risk_scale(probability):
    medium, high = RISK_LIMITS
    zones = [(medium, GOOD), (high - medium, WARN), (1 - high, BAD)]
    return Markup('<div class="rd-scale">'
                  + ''.join(f'<span style="flex:{width:.2f};background:{color}"></span>' for width, color in zones)
                  + f'<i style="left:{probability:.1%}"></i></div><div class="rd-ticks">'
                  + ''.join(f'<span style="left:{limit:.0%}">{limit:.0%}</span>' for limit in RISK_LIMITS) + '</div>')


def skeleton():
    st.html('<div class="rd-skeleton">' + '<div></div>' * 5 + '</div>')


def meter(name, share):
    return Markup(f'<div class="rd-meter"><div>{_html(name)}<b>{share:.0%}</b></div>'
                  f'<span class="track"><span style="width:{min(max(share, 0), 1):.1%}"></span></span></div>')


def callout(title, status, body=None, points=()):
    color = STATUS.get(status, NEUTRAL)
    items = ''.join(f'<li>{_html(p)}</li>' for p in points)
    st.html(f'<div class="rd-callout" style="border-color:{color};background:{STATUS_FILL[color]}">'
            f'<p class="rd-heading">{_html(title)}</p>'
            + (f'<p class="rd-note" style="color:{INK_2}">{_html(body)}</p>' if body else '')
            + (f'<ul>{items}</ul>' if items else '') + '</div>')


def facts(pairs):
    st.html('<dl class="rd-facts">' + ''.join(
        f'<div><dt>{_html(name)}</dt><dd>{_html(value)}</dd></div>' for name, value in pairs) + '</dl>')


def steps(pairs, lead=False):
    st.html('<dl class="rd-steps">' + ''.join(
        f'<dt>{_html(name)}</dt><dd{" class=lead" if lead and i == 0 else ""}>{_html(value)}</dd>'
        for i, (name, value) in enumerate(pairs)) + '</dl>')


def table(headers, rows, numeric=()):
    def cells(values, tag):
        return ''.join(f'<{tag}{" class=num" if i in numeric else ""}>{_html(v)}</{tag}>' for i, v in enumerate(values))

    body = ''.join(f'<tr>{cells(row, "td")}</tr>' for row in rows)
    st.html(f'<div class="rd-scroll"><table class="rd-table"><thead><tr>{cells(headers, "th")}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def api_failed(error):
    st.error(f'The scoring service did not answer. {error}', icon=':material/cloud_off:')
    if st.button('Try again', type='primary'):
        st.rerun()
