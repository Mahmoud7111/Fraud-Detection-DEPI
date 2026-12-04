"""Unified Streamlit entry point (Stage A): scoring, historical overview, and model results.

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

from dashboard import streamlit_dashboard

st.set_page_config(page_title="Fraud Screening", page_icon="🔎", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(145deg, #f5f7fb 0%, #fbfcfe 55%, #f1f5fb 100%);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f0f4fb 0%, #f8faff 100%);
        border-right: 1px solid #e1e8f2;
    }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1 { color: #14233b; font-weight: 720; letter-spacing: -0.035em; }
    h2, h3 { color: #1d2e49; letter-spacing: -0.02em; }
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1rem 1.15rem;
        box-shadow: 0 8px 24px rgba(27, 45, 76, 0.06);
    }
    [data-testid="stTabs"] button { font-weight: 600; }
    [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed #a9bad1;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.7);
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def historical_overview() -> None:
    streamlit_dashboard.render("overview")


def model_results() -> None:
    streamlit_dashboard.render("model")

screening_page = st.Page(
    str(ROOT / "app" / "streamlit_app.py"),
    title="Order Screening",
    icon="🔎",
    default=True,
)
dashboard_page = st.Page(
    historical_overview,
    title="Historical Overview",
    icon="📊",
)
model_page = st.Page(
    model_results,
    title="Model Results",
    icon="📈",
)

pg = st.navigation([screening_page, dashboard_page, model_page])
pg.run()
