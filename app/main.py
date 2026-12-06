"""Unified Streamlit entry point (Stage A): landing, scoring, overview, and model results.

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

from app import landing, theme  # noqa: E402
from dashboard import streamlit_dashboard  # noqa: E402

st.set_page_config(page_title="Fraud Screening", page_icon="🔎", layout="wide")
theme.inject()
st.logo(theme.WORDMARK_SVG, icon_image=theme.MARK_SVG, size="large")


def historical_overview() -> None:
    streamlit_dashboard.render("overview")


def model_results() -> None:
    streamlit_dashboard.render("model")


screening_page = st.Page(
    str(ROOT / "app" / "streamlit_app.py"),
    title="Order Screening",
    icon=":material/bolt:",
)
dashboard_page = st.Page(
    historical_overview,
    title="Historical Overview",
    icon=":material/monitoring:",
)
model_page = st.Page(
    model_results,
    title="Model Results",
    icon=":material/query_stats:",
)


def home() -> None:
    landing.render(screening_page, dashboard_page, model_page)


home_page = st.Page(
    home,
    title="Home",
    icon=":material/home:",
    default=True,
)

pg = st.navigation([home_page, screening_page, dashboard_page, model_page], position="top")
pg.run()
