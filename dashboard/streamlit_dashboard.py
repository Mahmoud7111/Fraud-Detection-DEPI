"""
Deployed historical dashboard (T6.4 wrapper).

`dashboard/build_dashboard.py` writes one standalone HTML file. Streamlit
Community Cloud needs a Python entry point, so this wrapper serves that file
unchanged — it adds no charts and rewrites no numbers.

Run from the project root:

    streamlit run dashboard/streamlit_dashboard.py

Build the HTML first:

    python dashboard/build_dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run` only puts dashboard/ on the path
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from src.config import DASHBOARD_OUT_DIR  # noqa: E402

HTML_FILE = DASHBOARD_OUT_DIR / "historical_dashboard.html"
# The page stacks every chart vertically; give the iframe room and let it scroll.
FRAME_HEIGHT = 8200

st.set_page_config(page_title="Fraud screening: historical analysis", page_icon="📊", layout="wide")

if not HTML_FILE.exists():
    st.error(
        "`dashboard/output/historical_dashboard.html` is missing. Build it first:\n\n"
        "```\npython dashboard/build_dashboard.py\n```"
    )
    st.stop()

st.caption(
    "Descriptive analysis of 151,112 historical transactions. "
    "Rates are historical, not model outputs."
)
components.html(HTML_FILE.read_text(encoding="utf-8"), height=FRAME_HEIGHT, scrolling=True)
