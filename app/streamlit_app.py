"""
Fraud screening app, Stage A (task T6.3): single order and CSV upload.

Owner: Dev E   Validation: Dev A and Dev C   Reviewer: Dev B

Run from the project root:

    streamlit run app/streamlit_app.py

The page logic lives in app/runner.py. This file is only the screen.
Uploaded data is processed in memory and is not stored.
"""
from __future__ import annotations

import hashlib
import sys
from datetime import date, time
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run` only puts app/ on the path
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit.errors import StreamlitAPIException  # noqa: E402

from app import runner  # noqa: E402
from app.validation import REQUIRED_ORDER_COLUMNS  # noqa: E402
from src.features import BROWSER_LEVELS, SEX_LEVELS, SOURCE_LEVELS  # noqa: E402

try:
    st.set_page_config(page_title="Fraud screening", page_icon="🔎", layout="wide")
except StreamlitAPIException:
    pass

_RESULT_CONFIG = {"risk_score": st.column_config.NumberColumn("risk_score", format="%.3f")}

# Ready-made form values so a live demo never has to type an IP address on stage.
_SINGLE_PRESETS = {
    "Typical order": {
        "signup": (date(2015, 3, 1), time(10, 0)),
        "purchase": (date(2015, 3, 5), time(14, 30)),
        "value": 45.0,
        "age": 35,
        "ip": "75.156.232.87",
        "device": "DEVICE-001",
        "source": "Seo",
        "browser": "Chrome",
        "sex": "M",
    },
    "Extreme case (1 s signup gap)": {
        "signup": (date(2015, 1, 8), time(17, 9, 35)),
        "purchase": (date(2015, 1, 8), time(17, 9, 36)),
        "value": 17.0,
        "age": 18,
        "ip": "75.156.232.87",
        "device": "CFMEDXBRTLYLV",
        "source": "Seo",
        "browser": "Chrome",
        "sex": "M",
    },
}


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------
def _mode_banner() -> None:
    if runner.model_available():
        st.success("Model loaded from models/. Scores are real model output.")
    else:
        st.warning(runner.NO_MODEL_NOTE)


def _show_results(results: pd.DataFrame, info: dict, *, download_name: str | None = None) -> None:
    if info["mode"] == "placeholder":
        st.caption("Placeholder scores (0.5). Ranking is off until a trained model is in models/.")
    elif info["note"]:
        st.error(info["note"])

    left, middle, right = st.columns(3)
    left.metric("Orders", f"{info['rows']:,}")
    middle.metric("Flagged for review", f"{info['flagged']:,}")
    right.metric("Could not be scored", f"{info['with_errors']:,}")

    st.dataframe(results, hide_index=True, column_config=_RESULT_CONFIG)
    if info["rows"]:
        st.caption(f"Flagged share: {info['flagged'] / info['rows']:.1%} of rows.")
    if download_name:
        st.download_button(
            "Download results (CSV)",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name=download_name,
            mime="text/csv",
        )


# --------------------------------------------------------------------------
# CSV upload
# --------------------------------------------------------------------------
def _batch_tab() -> None:
    st.subheader("Score a file of orders")
    st.caption(
        "Required columns: " + ", ".join(REQUIRED_ORDER_COLUMNS) + ". "
        "An optional order_ref column is kept in the output; without it rows are numbered."
    )
    uploaded = st.file_uploader("Orders CSV", type=["csv"])
    use_sample = st.checkbox("Use the sample batch instead", value=False, disabled=not runner.SAMPLE_BATCH.exists())

    if uploaded is not None:
        data, label = uploaded.getvalue(), uploaded.name
    elif use_sample:
        data, label = runner.SAMPLE_BATCH.read_bytes(), runner.SAMPLE_BATCH.name
    else:
        st.info("Upload a CSV, or tick the sample batch, to see a preview.")
        return

    try:
        orders = runner.read_orders(data)
    except Exception as exc:  # unreadable or empty file
        st.error(f"Could not read {label} as a CSV: {exc}")
        return
    if orders.empty:
        st.error(f"{label} has no rows.")
        return
    if len(orders) > runner.MAX_ROWS:
        st.error(f"{label} has {len(orders):,} rows. The limit is {runner.MAX_ROWS:,} per upload.")
        return

    st.markdown(f"**Preview of {label}**")
    st.dataframe(orders.head(20), hide_index=True)
    if len(orders) > 20:
        st.caption(f"Showing the first 20 of {len(orders):,} rows.")

    missing = [c for c in REQUIRED_ORDER_COLUMNS if c not in orders.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing) + ". Fix the file and upload it again.")
        return

    problems = runner.describe_problems(orders)
    blocked = len(problems[problems["blocks_scoring"]]) if len(problems) else 0
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(orders):,}")
    b.metric("Ready to score", f"{len(orders) - blocked:,}")
    c.metric("Rows with problems", f"{len(problems):,}")
    if len(problems):
        with st.expander("Rows with problems", expanded=blocked > 0):
            st.caption("Rows that block scoring stay in the results with the message in the error column.")
            st.dataframe(problems, hide_index=True)

    key = hashlib.sha1(data).hexdigest()
    if st.button("Score orders", type="primary", disabled=blocked == len(orders)):
        with st.spinner("Scoring..."):
            results, info = runner.run_scoring(orders)
        st.session_state["batch"] = {"key": key, "results": results, "info": info}

    saved = st.session_state.get("batch")
    if saved and saved["key"] == key:
        st.markdown("**Results**")
        _show_results(saved["results"], saved["info"], download_name="fraud_screening_results.csv")


# --------------------------------------------------------------------------
# Single order
# --------------------------------------------------------------------------
def _single_tab() -> None:
    st.subheader("Score one order")
    st.caption(
        "A single order has no history, so every count feature is 1. Device sharing is the "
        "model's main signal - score a CSV where the same device appears more than once to see it."
    )

    preset_name = st.radio(
        "Example",
        list(_SINGLE_PRESETS),
        horizontal=True,
        key="single_preset",
        help="Pick an example, then edit any field. Changing the example resets the form.",
    )
    preset = _SINGLE_PRESETS[preset_name]

    with st.form("single_order"):
        c1, c2 = st.columns(2)
        user_id = c1.number_input("User ID", min_value=0, value=1001, step=1)
        device_id = c2.text_input("Device ID", value=preset["device"]) or ""

        c3, c4 = st.columns(2)
        signup_date = c3.date_input("Signup date", value=preset["signup"][0])
        signup_clock = c4.time_input("Signup time", value=preset["signup"][1])

        c5, c6 = st.columns(2)
        purchase_date = c5.date_input("Purchase date", value=preset["purchase"][0])
        purchase_clock = c6.time_input("Purchase time", value=preset["purchase"][1])

        c7, c8, c9 = st.columns(3)
        purchase_value = c7.number_input(
            "Purchase value", min_value=0.0, value=preset["value"], step=1.0
        )
        age = c8.number_input("Age", min_value=0, max_value=120, value=preset["age"], step=1)
        ip_address = c9.text_input("IP address", value=preset["ip"]) or ""

        c10, c11, c12 = st.columns(3)
        source = c10.selectbox(
            "Source", sorted(SOURCE_LEVELS), index=sorted(SOURCE_LEVELS).index(preset["source"])
        )
        browser = c11.selectbox(
            "Browser", sorted(BROWSER_LEVELS), index=sorted(BROWSER_LEVELS).index(preset["browser"])
        )
        sex = c12.selectbox(
            "Sex", sorted(SEX_LEVELS), index=sorted(SEX_LEVELS).index(preset["sex"])
        )

        submitted = st.form_submit_button("Score order", type="primary")

    if not submitted:
        return

    if purchase_value is None:
        st.error("Enter a numeric purchase value.")
        return
    if age is None:
        st.error("Enter an age.")
        return
    if user_id is None:
        st.error("Enter a user ID.")
        return

    order = pd.DataFrame(
        [
            {
                "order_ref": "SINGLE",
                "user_id": int(user_id),
                "signup_time": f"{signup_date:%Y-%m-%d} {signup_clock:%H:%M:%S}",
                "purchase_time": f"{purchase_date:%Y-%m-%d} {purchase_clock:%H:%M:%S}",
                "purchase_value": float(purchase_value),
                "device_id": device_id.strip(),
                "source": source,
                "browser": browser,
                "sex": sex,
                "age": int(age),
                "ip_address": ip_address.strip(),
            }
        ]
    )
    with st.spinner("Scoring..."):
        results, info = runner.run_scoring(order)
    row = results.iloc[0]

    error = row["error"]
    if isinstance(error, str) and error:
        st.error(f"This order could not be scored: {error}")
        return
    risk_score_value = row["risk_score"]
    if not isinstance(risk_score_value, (int, float)):
        st.error("This order has no risk score. Check the scoring status and try again.")
        return
    risk_score = float(cast(float, risk_score_value))
    if pd.isna(risk_score):
        st.error("This order has no risk score. Check the scoring status and try again.")
        return
    review_flag = bool(row["review_flag"])
    if info["mode"] == "placeholder":
        st.caption("Placeholder score (0.5), not model output.")

    threshold = runner.review_threshold()
    left, right = st.columns(2)
    left.metric("Risk score", f"{risk_score:.3f}")
    right.metric("Flag for review", "Yes" if review_flag else "No")

    cut = f" (threshold {threshold:.3f})" if threshold is not None else ""
    if review_flag:
        st.error(f"Decision: send to manual review{cut}.")
    else:
        st.success(f"Decision: auto-approve{cut}.")
    st.caption(
        "The score is a ranking score, not a calibrated probability: "
        "the threshold was chosen on validation data, not on the test set."
    )


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.title("Fraud screening")
st.caption("Checks purchases at the moment of order placement and ranks them for manual review.")
_mode_banner()

tab_batch, tab_single = st.tabs(["Upload a CSV", "Single order"])
with tab_batch:
    _batch_tab()
with tab_single:
    _single_tab()