"""Unified Streamlit entry point (Stage A): Order Screening + Historical Dashboard.

Run from the project root:

    streamlit run app/main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Fraud Screening", page_icon="🔎", layout="wide")

screening_page = st.Page(
    str(ROOT / "app" / "streamlit_app.py"),
    title="Order Screening",
    icon="🔎",
    default=True,
)
dashboard_page = st.Page(
    str(ROOT / "dashboard" / "streamlit_dashboard.py"),
    title="Historical Dashboard & Model Results",
    icon="📊",
)

pg = st.navigation([screening_page, dashboard_page])
pg.run()
