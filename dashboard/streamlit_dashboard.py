"""
Historical fraud dashboard, Streamlit version (T4.5).

Owner: Dev E.  Numbers come from dashboard/analysis.py, the same code that
builds the HTML dashboard, so the two show the same figures.

Run from the project root:

    streamlit run dashboard/streamlit_dashboard.py

These rates use the whole dataset. They describe the past and are NOT model
inputs (see the note on the page).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, cast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run` only puts the script folder on the path
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import analysis as an  # noqa: E402
from dashboard import snapshot as snap  # noqa: E402
from src.config import TRANSACTIONS_CLEAN, TRANSACTIONS_MERGED  # noqa: E402

BAR_COLOR = "#0F5D52"
LIGHT_COLOR = "#B9C9C3"  # groups with fewer than MIN_ORDERS orders
CHART_FONT = "Instrument Sans, Segoe UI, sans-serif"
HOVER = (
    "%{x}<br>fraud rate %{y:.2f}%"
    "<br>%{customdata[0]:,} orders, %{customdata[1]:,} frauds<extra></extra>"
)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _source() -> Path | None:
    if TRANSACTIONS_MERGED.exists():
        return TRANSACTIONS_MERGED
    if TRANSACTIONS_CLEAN.exists():
        return TRANSACTIONS_CLEAN
    return None


@st.cache_data(show_spinner="Loading transactions...")
def load(path_str: str):
    return an.load_transactions(path_str)


class _SnapshotAnalysis:
    """Same interface as `dashboard.analysis`, served from the committed snapshot.

    The deployed page has no `data/` directory, so it reads
    `dashboard/output/snapshot.json` instead. Every table in it was produced by
    the real analysis functions in `scripts/10_export_dashboard_snapshot.py`.
    """

    MIN_ORDERS = an.MIN_ORDERS

    def __init__(self, payload: dict):
        self.payload = payload
        self.tables = payload["tables"]

    def overview(self, _df=None) -> dict:
        return self.payload["overview"]

    def has(self, name: str) -> bool:
        return name in self.tables

    def _table(self, name: str):
        if name not in self.tables:
            raise KeyError(f"snapshot has no '{name}' table")
        return self.tables[name].copy()

    def by_category(self, _df, column: str):
        return self._table(column)

    def by_age(self, _df):
        return self._table("age")

    def by_purchase_value(self, _df):
        return self._table("purchase_value")

    def by_signup_gap(self, _df):
        return self._table("signup_gap")

    def by_hour(self, _df):
        return self._table("hour")

    def by_month(self, _df):
        return self._table("month")

    def by_device_sharing(self, _df):
        return self._table("device_sharing")

    def by_country(self, _df):
        return self._table("country")

    def by_flag(self, _df, column: str):
        return self._table(column)

    def by_cpi(self, _df):
        return self._table("cpi")


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def rate_chart(table, title: str, overall: float, x_title: str = ""):
    t = table.copy()
    t["fraud_rate_pct"] = t["fraud_rate"] * 100
    t["light"] = t["low_n"]
    fig = px.bar(
        t,
        x="group",
        y="fraud_rate_pct",
        color="light",
        color_discrete_map={False: BAR_COLOR, True: LIGHT_COLOR},
        custom_data=["orders", "frauds"],
        title=title,
        labels={"group": x_title, "fraud_rate_pct": "fraud rate (%)"},
    )
    fig.update_traces(hovertemplate=HOVER)
    fig.update_layout(
        showlegend=False,
        margin=dict(t=60, b=40),
        yaxis_ticksuffix="%",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=CHART_FONT, color="#0E1B18", size=12),
        title=dict(font=dict(family=CHART_FONT, size=14)),
    )
    fig.add_hline(
        y=overall * 100,
        line_dash="dash",
        line_color="#8FA39B",
    )
    fig.update_xaxes(type="category", showgrid=False, linecolor="#DCE2DE")
    fig.update_yaxes(gridcolor="#E6EBE7", zeroline=False)
    return fig


def show_table(table) -> None:
    shown = table.copy()
    shown["fraud_rate"] = (shown["fraud_rate"] * 100).round(2)
    st.dataframe(
        shown.rename(columns={"fraud_rate": "fraud rate (%)"}),
        hide_index=True,
    )


def section(table, title: str, overall: float, x_title: str = "") -> None:
    st.plotly_chart(
        rate_chart(table, title, overall, x_title),
        config={"displayModeBar": False},
    )
    with st.expander("Table with counts"):
        show_table(table)
    note = f"Dashed line: overall fraud rate {overall * 100:.2f}%."
    if table["low_n"].any():
        note += f" Lighter bars: fewer than {an.MIN_ORDERS} orders, read with care."
    st.caption(note)


# --------------------------------------------------------------------------
# Model results (T6.1)
# --------------------------------------------------------------------------
def _snapshot_model(snapshot_model: dict) -> None:
    """Render the T6.1 numbers stored in the snapshot (deployed page, no data/)."""
    metrics = snapshot_model["metrics"]
    threshold = float(snapshot_model["threshold"])

    a, b, c, d = st.columns(4)
    a.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
    b.metric("Threshold", f"{threshold:.4f}")
    c.metric("Flagged", f"{snapshot_model['flagged']:,}")
    d.metric("Frauds caught", f"{snapshot_model['caught']:,} of {snapshot_model['frauds']:,}")

    numeric = sorted((k, v) for k, v in metrics.items() if isinstance(v, (int, float)))
    with st.expander("All metrics"):
        st.dataframe(
            pd.DataFrame(
                {
                    "metric": [key for key, _ in numeric],
                    "value": [value for _, value in numeric],
                }
            ),
            hide_index=True,
        )
        for key in ("confusion", "frauds_in_top_k"):
            if isinstance(metrics.get(key), dict):
                st.markdown(f"**{key}**")
                st.json(metrics[key])

    left, right = st.columns(2)
    with left:
        st.markdown("**Flagged orders (highest risk first, top 20)**")
        st.dataframe(pd.DataFrame(snapshot_model.get("flagged_rows", [])), hide_index=True)
    with right:
        st.markdown("**Missed frauds (highest scores, top 20)**")
        st.dataframe(pd.DataFrame(snapshot_model.get("missed_rows", [])), hide_index=True)


def model_tab(snapshot_model: dict | None = None) -> None:
    """Model results on the test set (T6.1). Needs models/ and data/processed/features.csv."""
    import json

    import joblib

    from src.config import FEATURES_CSV, MODEL_PIPELINE, THRESHOLD_JSON
    from src.evaluation import evaluate

    st.caption(
        "Test set only. This is the final evaluation (T5.5): do not change the model or the "
        "threshold based on this page. An order is flagged when its score is at or above the threshold."
    )
    if not (MODEL_PIPELINE.exists() and THRESHOLD_JSON.exists() and FEATURES_CSV.exists()):
        if snapshot_model:
            _snapshot_model(snapshot_model)
            return
        st.info("No trained model yet. models/ and features.csv are needed for this tab.")
        return

    # Training utilities import MLflow, which is intentionally absent from the
    # slim Community Cloud runtime. Import them only when local feature data is
    # available and the live evaluation path will actually run.
    from src.modeling.pipeline import load_splits

    @st.cache_resource(show_spinner="Loading model...")
    def _pipeline():
        return joblib.load(MODEL_PIPELINE)

    threshold = float(json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))["threshold"])
    _, _, _, _, X_test, y_test = load_splits()
    scores = _pipeline().predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, scores, threshold=threshold)

    ids = pd.read_csv(
        FEATURES_CSV,
        usecols=lambda column: column in {"transaction_id", "split"},
    )
    test_ids = cast(
        pd.Series,
        ids.loc[ids["split"] == "test", "transaction_id"],
    ).to_numpy()
    test_labels = cast(pd.Series, pd.Series(y_test)).reset_index(drop=True).to_numpy()
    results = pd.DataFrame(
        {
            "transaction_id": test_ids,
            "class": test_labels,
            "risk_score": scores,
        }
    )
    results["flagged"] = results["risk_score"] >= threshold

    frauds = len(results[results["class"] == 1])
    caught = len(results[(results["class"] == 1) & results["flagged"]])
    flagged = len(results[results["flagged"]])

    a, b, c, d = st.columns(4)
    a.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
    b.metric("Threshold", f"{threshold:.4f}")
    c.metric("Flagged", f"{flagged:,}")
    d.metric("Frauds caught", f"{caught:,} of {frauds:,}")

    numeric = sorted((k, v) for k, v in metrics.items() if isinstance(v, (int, float)))
    with st.expander("All metrics"):
        st.dataframe(
            pd.DataFrame(
                {
                    "metric": [key for key, _ in numeric],
                    "value": [value for _, value in numeric],
                }
            ),
            hide_index=True,
        )
        for key in ("confusion", "frauds_in_top_k"):
            if isinstance(metrics.get(key), dict):
                st.markdown(f"**{key}**")
                st.json(metrics[key])

    left, right = st.columns(2)
    with left:
        st.markdown("**Flagged orders (highest risk first, top 20)**")
        flagged = cast(pd.DataFrame, results.loc[results["flagged"]])
        st.dataframe(flagged.nlargest(20, ["risk_score"]), hide_index=True)
    with right:
        st.markdown("**Missed frauds (highest scores, top 20)**")
        missed = results[(results["class"] == 1) & ~results["flagged"]]
        st.dataframe(cast(pd.DataFrame, missed).nlargest(20, ["risk_score"]), hide_index=True)


def render(view: Literal["overview", "model"]) -> None:
    """Render one unified-app page without executing page content at import time."""
    if view == "model":
        st.title("Model results")
        payload = snap.load()
        snapshot_model = payload.get("model") if payload is not None else None
        model_tab(snapshot_model or None)
        return

    source = _source()
    if source is not None:
        df = load(str(source))
        snapshot_analysis = None
        overall = an.overview(df)
        data_label = source.name
    else:
        payload = snap.load()
        if payload is None:
            st.error(
                "No data file found and no dashboard snapshot. Build the data "
                "(run scripts/03_build_dataset.py) or the snapshot "
                "(run scripts/10_export_dashboard_snapshot.py), then reload this page."
            )
            return
        df = pd.DataFrame()
        snapshot_analysis = _SnapshotAnalysis(payload)
        overall = payload["overview"]
        data_label = f"{payload.get('source') or 'snapshot'} (precomputed snapshot)"

    analysis = an if snapshot_analysis is None else snapshot_analysis
    overall_rate = overall["fraud_rate"]

    def has_column(name: str) -> bool:
        if snapshot_analysis is None:
            column = {"cpi": "cpi_score"}.get(name, name)
            return column in df.columns
        return snapshot_analysis.has(name)

    st.title("Historical overview")
    st.caption("Descriptive only: these rates describe past orders and are not model inputs.")
    st.sidebar.markdown("**Data**")
    st.sidebar.write(data_label)
    st.sidebar.write(f"{overall['orders']:,} orders")
    st.sidebar.write(f"{overall['first_purchase']:%Y-%m-%d} to {overall['last_purchase']:%Y-%m-%d}")

    a, b, c, d = st.columns(4)
    a.metric("Orders", f"{overall['orders']:,}")
    b.metric("Frauds", f"{overall['frauds']:,}")
    c.metric("Fraud rate", f"{overall_rate * 100:.2f}%")
    d.metric("Purchases from", f"{overall['first_purchase']:%Y-%m-%d}")

    tab_customer, tab_age_value, tab_timing, tab_devices, tab_ip = st.tabs(
        ["Customer and channel", "Age and order value", "Timing", "Shared devices", "IP and country"]
    )

    with tab_customer:
        section(analysis.by_category(df, "browser"), "Fraud rate by browser", overall_rate, "browser")
        section(analysis.by_category(df, "source"), "Fraud rate by source", overall_rate, "source")
        section(analysis.by_category(df, "sex"), "Fraud rate by sex", overall_rate, "sex")

    with tab_age_value:
        section(analysis.by_age(df), "Fraud rate by age band", overall_rate, "age")
        section(
            analysis.by_purchase_value(df),
            "Fraud rate by purchase value (equal-size bands)",
            overall_rate,
            "value",
        )

    with tab_timing:
        st.info(
            "Orders where signup and purchase are within one second are all fraud in this dataset. "
            "Do not use the gap as a rule on its own."
        )
        section(analysis.by_signup_gap(df), "Fraud rate by time from signup to purchase", overall_rate, "gap")
        section(analysis.by_hour(df), "Fraud rate by hour of purchase", overall_rate, "hour")
        section(analysis.by_month(df), "Fraud rate by month of purchase", overall_rate, "month")

    with tab_devices:
        section(
            analysis.by_device_sharing(df),
            "Fraud rate by number of users on the same device",
            overall_rate,
            "users",
        )

    with tab_ip:
        if has_column("country"):
            section(analysis.by_country(df), "Fraud rate by country (top 15 by orders)", overall_rate, "country")
        else:
            st.info("Country data is only in the merged file (transactions_merged.csv). Build it to see this tab.")
        if has_column("proxy"):
            section(analysis.by_flag(df, "proxy"), "Fraud rate for proxy IPs", overall_rate, "proxy")
        if has_column("hosting"):
            section(
                analysis.by_flag(df, "hosting"),
                "Fraud rate for hosting / datacenter IPs",
                overall_rate,
                "hosting",
            )
        if has_column("cpi"):
            section(analysis.by_cpi(df), "Fraud rate by country corruption score (CPI)", overall_rate, "CPI band")


if __name__ == "__main__":
    from streamlit.errors import StreamlitAPIException

    try:
        st.set_page_config(page_title="Historical fraud dashboard", page_icon="📊", layout="wide")
    except StreamlitAPIException:
        pass
    render("overview")
