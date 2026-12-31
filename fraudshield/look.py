"""The app's look: one indigo ink on grey, lavender tiles and hand-drawn icons."""

from base64 import b64encode

INK, SOFT, TILE, GRID = "#1c00b8", "#8f82dc", "#e5e2f4", "#c9c7d3"


def drawing(paths, size, colour=INK):
    """An inline image, because Streamlit strips raw SVG from HTML."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none" stroke="{colour}" stroke-width="2.6" '
            f'stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')
    return f'<img alt="" width="{size}" height="{size}" src="data:image/svg+xml;base64,{b64encode(svg.encode()).decode()}">'


SHIELD = ('<path d="M32 6.500c-6 5-13.500 7-21 7.200-.6 17 2.500 33.500 20.600 43.800C49.500 48 53.800 31 52.600 13.300 45 13.500 38 11 31.500 6"/>'
          '<path d="M23 22.500c6-.6 12 .2 18.500-.4M23.300 29.200c6.200.3 12-.5 17.900 0M24 22.700c12-1.500 13 12.500.6 12.700L36.500 47"/>')
GATE = ('<path d="M14 57c.4-12-.5-23 .2-34M8 57.300c4.500-.5 9 .3 13-.2M14.500 27c14 .6 29-.6 43 .2M14.300 34c14-.5 29 .7 43-.1'
        'M57.500 27.200c.4 2.300-.2 4.600.2 6.700M25 27.300l-4 6.300M36 27l-4 6.700M47 27l-4 6.700"/>')
ARROW = '<path d="M7 33c16-1.200 32 .8 48-.4M41 18.500c4.500 5 9.500 9.500 14.500 14C50 37 45.500 41.500 41.500 47"/>'

CSS = f"""<style>
[data-testid="stHeader"] {{ background: #dedede; }}
.block-container {{ max-width: 1120px; padding-top: 3rem; }}
h1, h2, h3 {{ font-weight: 600 !important; letter-spacing: -0.02em; }}
h1 {{ font-size: 2.1rem !important; text-align: center; }}
h2 {{ font-size: 1.4rem !important; }}
h3 {{ font-size: 1.25rem !important; }}
.hero {{ text-align: center; color: {INK}; }}
.hero p {{ margin: .25rem auto 1rem; max-width: 62ch; }}
[data-testid="stCaptionContainer"] {{ color: #4632b8; opacity: 1; }}
[data-testid="stMetric"], .st-key-passed, .st-key-note {{
  background: {TILE}; border: 1.5px solid #fff; border-radius: 22px; padding: 1rem 1.25rem; }}
[data-testid="stMetricValue"] {{ font-size: 1.9rem; }}
.st-key-held {{ background: {INK}; border: 1.5px solid #fff; border-radius: 22px; padding: 1.25rem; }}
.st-key-held * {{ color: #fff !important; }}
.st-key-passed {{ padding: 1.25rem; }}
[role="radiogroup"] {{ background: {TILE}; border: 1.5px solid #fff; border-radius: 20px; padding: 6px; gap: 4px;
  width: 100%; flex-wrap: nowrap !important; }}
[role="radiogroup"] label {{ flex: 1; justify-content: center; margin: 0 !important; padding: .6rem .3rem !important;
  border-radius: 14px; cursor: pointer; }}
[data-testid="stRadio"], [data-testid="stRadioGroup"] {{ width: 100%; }}
[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[role="radiogroup"] > * {{ flex: 1; }}
[role="radiogroup"] label p {{ white-space: nowrap; }}
[role="radiogroup"] label:has(input:checked) {{ background: {INK}; }}
[role="radiogroup"] label:has(input:checked) * {{ color: #fff !important; }}
[role="radiogroup"] label:has(input:focus-visible) {{ outline: 2.5px solid {INK}; outline-offset: 2px; }}
::selection {{ background: {INK}; color: #fff; }}
</style>"""
