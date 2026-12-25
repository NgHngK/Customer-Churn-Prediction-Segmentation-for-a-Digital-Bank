INK = '#1a2433'
INK_2 = '#5a6676'
GRID = '#e8ebef'
AXIS = '#c0c7d0'
SURFACE = '#ffffff'
PAGE = '#f5f7fa'
SERIES = ['#257de0', '#f47230', '#00b894']
SERIES_SOFT = '#9dc8f7'
RAISES, LOWERS = '#dc3c3d', '#257de0'

GOOD, WARN, BAD, NEUTRAL = '#0aac23', '#fbb315', '#dc3c3d', '#9aa0a6'
GOOD_TEXT, WARN_TEXT, BAD_TEXT = '#006c10', '#8a5a00', '#a8282a'

RISK_LIMITS = (0.15, 0.35)
RISK_ORDER = ['High', 'Medium', 'Low']
PRIORITY_ORDER = ['P1 - Save now', 'P2 - Save efficiently', 'P3 - Nurture', 'P4 - Low touch']

STATUS = {
    'High': BAD, 'Medium': WARN, 'Low': GOOD,
    'RETRAIN': BAD, 'WARNING': WARN, 'OK': GOOD, 'INSUFFICIENT_DATA': NEUTRAL,
    'P1 - Save now': BAD, 'P2 - Save efficiently': WARN, 'P3 - Nurture': NEUTRAL, 'P4 - Low touch': NEUTRAL,
}
STATUS_TEXT = {BAD: BAD_TEXT, WARN: WARN_TEXT, GOOD: GOOD_TEXT, NEUTRAL: INK_2}
STATUS_FILL = {BAD: '#fdeeee', WARN: '#fff6e0', GOOD: '#e9f8ec', NEUTRAL: '#f0f2f5'}

CSS = f'''
<style>
[data-testid="stMainBlockContainer"] {{ max-width: 1400px; padding: 2.5rem 2.75rem 3rem; }}
[data-testid="stAppViewContainer"] {{ background: {PAGE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stProgress"] [role="progressbar"] > div {{ background-color: #d5dde8; }}
[data-testid="stMain"] [data-testid="stCaptionContainer"], [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{
  color: {INK_2}; opacity: 1; }}
[data-testid="stSidebarNavLink"] {{ padding-top: 4px; padding-bottom: 4px; }}
[class*="st-key-grid-"] [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
[class*="st-key-grid-"] [data-testid="stColumn"] {{ flex: 1 1 var(--col, 220px); min-width: var(--col, 220px); }}
[class*="st-key-grid-half"] {{ --col: 380px; }}
.st-key-grid-half-strategy {{ --col: 300px !important; }}
[class*="st-key-grid-filters"] {{ --col: 150px; }}
[data-testid="stMain"] button, [data-testid="stMain"] a {{ transition: background-color .15s ease, border-color .15s ease; }}
[data-testid="stMain"] button:focus-visible, [data-testid="stMain"] a:focus-visible,
[data-testid="stSidebar"] a:focus-visible {{ outline: 3px solid #7fb2f0; outline-offset: 2px; }}
[class*="st-key-card-"] {{ background: {SURFACE}; border: 1px solid #dfe4ea; border-radius: 12px; padding: 18px 20px; }}
[class*="st-key-hero-"] {{ background: linear-gradient(120deg, #10294b 0%, #17498f 100%); border-radius: 14px;
  padding: 24px 26px; }}
[class*="st-key-hero-"] .rd-heading, [class*="st-key-hero-"] dd, [class*="st-key-hero-"] .rd-hero-title {{ color: #ffffff !important; }}
[class*="st-key-hero-"] dt, [class*="st-key-hero-"] .rd-note {{ color: #c6d6ec !important; }}
[class*="st-key-hero-"] button {{ background: transparent; border-color: #8fb0dc; color: #ffffff; }}
[class*="st-key-hero-"] button:hover {{ background: rgba(255, 255, 255, .12); border-color: #ffffff; color: #ffffff; }}
[class*="st-key-hero-"] button[kind="primary"] {{ background: #ffffff; border-color: #ffffff; color: #10294b; font-weight: 600; }}
[class*="st-key-hero-"] button[kind="primary"]:hover {{ background: #e4ecf8; color: #10294b; }}
[class*="st-key-hero-"] button p {{ color: inherit; font-weight: inherit; }}
.rd-hero-title {{ font-size: 1.5rem; font-weight: 600; line-height: 1.3; margin: 0; padding: 0; }}
.rd-hero-body {{ color: #dbe6f5; font-size: .98rem; line-height: 1.5; margin: 6px 0 0; max-width: 100ch; }}
.rd-hero-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 16px 28px; margin: 20px 0 4px; }}
.rd-hero-stats b {{ display: block; color: #ffffff; font-size: 2rem; font-weight: 600; line-height: 1.2; }}
.rd-hero-stats span {{ color: #c6d6ec; font-size: .88rem; }}
.st-key-card-priority-p1 {{ background: #fff6f6; border-color: #f0b9b9; }}
.st-key-card-priority-p2 {{ background: #fffaf0; border-color: #f0d597; }}
[class*="st-key-card-strategy-"] {{ border-color: #a9c6ec; }}
.rd-goal {{ background: #eaf2fc; border-radius: 8px; padding: 14px 16px; margin-top: 4px; }}
.rd-goal p {{ margin: 0; }}
.rd-goal p + p {{ font-size: 1.08rem; font-weight: 600; line-height: 1.45; color: {INK}; margin-top: 2px; }}
.rd-title {{ font-size: 1.75rem; font-weight: 600; line-height: 1.25; color: {INK}; margin: 0; padding: 0; }}
.rd-subtitle {{ color: {INK_2}; margin: 4px 0 0; font-size: .95rem; }}
.rd-section {{ font-size: 1.15rem; font-weight: 600; color: {INK}; margin: 14px 0 0; padding: 0; }}
.rd-heading {{ font-size: 1rem; font-weight: 600; color: {INK}; margin: 0; padding: 0; }}
.rd-note {{ color: {INK_2}; font-size: .85rem; line-height: 1.45; margin: 3px 0 0; }}
.rd-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 14px; }}
.rd-kpi-box {{ container-type: inline-size; }}
.rd-kpis.four {{ grid-template-columns: repeat(4, 1fr); }}
@container (max-width: 760px) {{ .rd-kpis.four {{ grid-template-columns: repeat(2, 1fr); }} }}
.rd-kpi {{ background: {SURFACE}; border: 1px solid #dfe4ea; border-radius: 12px; padding: 16px 18px; }}
.rd-kpi.alert {{ background: #fff6f6; border-color: #f0b9b9; }}
.rd-kpi.watch {{ background: #fffaf0; border-color: #f0d597; }}
.rd-kpi .top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }}
.rd-scale {{ position: relative; display: flex; height: 8px; margin: 12px 0 5px; gap: 2px; }}
.rd-scale span {{ border-radius: 2px; }}
.rd-scale i {{ position: absolute; top: -4px; width: 4px; height: 16px; border-radius: 2px; background: {INK};
  box-shadow: 0 0 0 2px {SURFACE}; transform: translateX(-50%); }}
.rd-ticks {{ position: relative; height: 16px; font-size: .78rem; color: {INK_2}; }}
.rd-ticks span {{ position: absolute; transform: translateX(-50%); }}
.rd-skeleton {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
.rd-skeleton div {{ height: 120px; border-radius: 12px; background: #e6eaf0; animation: rd-pulse 1.4s ease-in-out infinite; }}
.rd-skeleton div:first-child {{ grid-column: 1 / -1; height: 220px; }}
@keyframes rd-pulse {{ 50% {{ opacity: .5; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; transition: none !important; }} }}
.rd-label {{ color: {INK_2}; font-size: .82rem; margin: 0 0 4px; }}
.rd-value {{ font-size: 1.7rem; font-weight: 600; line-height: 1.25; color: {INK}; }}
.rd-value.text {{ font-size: 1.1rem; line-height: 1.4; }}
.rd-badge {{ display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px; border-radius: 999px;
  font-weight: 600; font-size: .82rem; line-height: 1.5; white-space: nowrap; }}
.rd-badge i {{ width: 8px; height: 8px; border-radius: 50%; }}
.rd-meter {{ margin-top: 10px; }}
.rd-meter div {{ display: flex; justify-content: space-between; font-size: .82rem; color: {INK_2}; margin-bottom: 4px; }}
.rd-meter b {{ color: {INK}; font-weight: 600; }}
.rd-meter span.track {{ display: block; height: 6px; border-radius: 3px; background: #e4ecf6; overflow: hidden; }}
.rd-meter span.track span {{ display: block; height: 100%; border-radius: 3px; background: {SERIES[0]}; }}
.rd-callout {{ border-left: 4px solid; border-radius: 8px; padding: 14px 18px; }}
.rd-callout .rd-heading {{ font-size: 1.1rem; }}
.rd-callout ul {{ margin: 8px 0 0; padding-left: 18px; color: {INK}; font-size: .92rem; line-height: 1.6; }}
dl.rd-facts, dl.rd-steps, .rd-facts dd, .rd-steps dd {{ margin-left: 0 !important; padding-left: 0 !important; }}
.rd-facts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 14px 20px; margin: 0; }}
.rd-facts dt {{ color: {INK_2}; font-size: .82rem; font-weight: 400; }}
.rd-facts dd {{ margin: 2px 0 0; color: {INK}; font-weight: 600; font-size: 1rem; }}
.rd-steps {{ margin: 0; }}
.rd-steps dt {{ color: {INK_2}; font-size: .82rem; font-weight: 400; margin-top: 12px; }}
.rd-steps dd {{ margin: 2px 0 0; color: {INK}; line-height: 1.5; font-size: .95rem; }}
.rd-steps dt:first-child {{ margin-top: 0; }}
.rd-steps dd.lead {{ font-size: 1.1rem; font-weight: 600; }}
.rd-legend {{ display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: .85rem; color: {INK_2}; }}
.rd-legend span {{ display: inline-flex; align-items: center; gap: 7px; }}
.rd-legend i {{ width: 11px; height: 11px; border-radius: 3px; }}
.rd-scroll {{ overflow-x: auto; }}
.rd-table {{ width: 100%; border-collapse: collapse; font-size: .9rem; color: {INK}; }}
.rd-table th {{ text-align: left; color: {INK_2}; font-weight: 600; font-size: .82rem; padding: 8px 14px 8px 0;
  border-bottom: 1px solid {AXIS}; vertical-align: bottom; }}
.rd-table td {{ padding: 9px 14px 9px 0; border-bottom: 1px solid {GRID}; vertical-align: top; }}
.rd-table tr:last-child td {{ border-bottom: 0; }}
.rd-table .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.rd-table th:last-child, .rd-table td:last-child {{ padding-right: 0; }}
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding-top: 4.5rem; }}
  .rd-value {{ font-size: 1.45rem; }}
}}
</style>
'''
