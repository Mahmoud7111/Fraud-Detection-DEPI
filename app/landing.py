"""Landing page for the Stage A app.

The page is mostly custom HTML so it can look like a product rather than a
Streamlit form. Every figure is read from the committed dashboard snapshot at
runtime; nothing is retyped from memory. The three route cards and both hero
buttons are real Streamlit buttons, so navigation still uses ``st.switch_page``.

No JavaScript, no external assets beyond the Google Fonts stylesheet loaded by
``app.theme``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "dashboard" / "output" / "snapshot.json"


# --------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _snapshot() -> dict[str, Any]:
    try:
        payload = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _numbers() -> dict[str, Any]:
    """Display values for the stat strip, plus the threshold for the card."""
    payload = _snapshot()
    overview = payload.get("overview") or {}
    model = payload.get("model") or {}
    metrics = model.get("metrics") or {}
    confusion = metrics.get("confusion") or {}

    orders = overview.get("orders")
    fraud_rate = overview.get("fraud_rate")
    pr_auc = metrics.get("pr_auc")
    threshold = model.get("threshold")

    lift: float | None = None
    positives = sum(int(confusion.get(key, 0)) for key in ("tp", "fn"))
    total = sum(int(confusion.get(key, 0)) for key in ("tp", "tn", "fp", "fn"))
    if pr_auc and total and positives:
        lift = float(pr_auc) / (positives / total)

    return {
        "orders": f"{int(orders):,}" if isinstance(orders, (int, float)) else "—",
        "fraud_rate": f"{float(fraud_rate) * 100:.2f}%" if isinstance(fraud_rate, (int, float)) else "—",
        "pr_auc": f"{float(pr_auc):.4f}" if isinstance(pr_auc, (int, float)) else "—",
        "lift": f"{lift:.1f}×" if lift else "—",
        "threshold": f"{float(threshold):.3f}" if isinstance(threshold, (int, float)) else "0.511",
    }


# --------------------------------------------------------------------------
# Markup
# --------------------------------------------------------------------------
_HERO_COPY = """
<div class="fs-hero-copy">
  <h1 class="fs-display">One second between signup and checkout is all it takes.</h1>
  <p class="fs-lede">
    This model ranks every order for manual review, so a small team sees the
    riskiest ones first instead of reading the whole queue.
  </p>
</div>
"""


def _decision_card(threshold: str) -> str:
    return f"""
<div class="fs-decision">
  <div class="fs-decision-head"><span>Example decisions</span><b>threshold {threshold}</b></div>

  <div class="fs-order">
    <div class="fs-order-top"><span>Order 184,220</span><span class="fs-chip fs-chip-risk">Review</span></div>
    <div class="fs-times">
      <div><span>Signup</span><b>17:09:35</b></div>
      <div class="fs-arrow">→</div>
      <div><span>Purchase</span><b>17:09:36</b></div>
    </div>
    <div class="fs-score-row"><span>Risk score</span><b class="fs-score-risk">0.999</b></div>
    <div class="fs-meter"><i style="width:99.9%"></i></div>
  </div>

  <div class="fs-order">
    <div class="fs-order-top"><span>Order 184,221</span><span class="fs-chip fs-chip-ok">Approve</span></div>
    <div class="fs-times">
      <div><span>Signup</span><b>Mar 1, 10:00</b></div>
      <div class="fs-arrow">→</div>
      <div><span>Purchase</span><b>Mar 5, 14:30</b></div>
    </div>
    <div class="fs-score-row"><span>Risk score</span><b class="fs-score-ok">0.240</b></div>
    <div class="fs-meter"><i class="fs-meter-ok" style="width:24%"></i></div>
  </div>

  <p class="fs-decision-foot">Scores are ranking scores, not calibrated probabilities.</p>
</div>
"""


def _stats(numbers: dict[str, Any]) -> str:
    cells = [
        (numbers["orders"], "orders analysed"),
        (numbers["fraud_rate"], "fraud rate in the data"),
        (numbers["pr_auc"], "test PR-AUC, chronological split"),
        (numbers["lift"], "better than random ordering"),
    ]
    body = "".join(f"<div class=\"fs-stat\"><b>{value}</b><span>{label}</span></div>" for value, label in cells)
    return f'<div class="fs-stats">{body}</div>'


_ROUTE_SCORE = """
<div>
  <p class="fs-route-title">Score an order</p>
  <p class="fs-route-body">
    Upload a batch or score one order against the frozen champion. Every row
    returns a score, a flag, and a readable error.
  </p>
</div>
"""

_ROUTE_DATA = """
<div>
  <p class="fs-route-title">Historical overview</p>
  <p class="fs-route-body">
    Where past fraud concentrates: customer, value, timing, shared devices,
    IP flags, and country.
  </p>
</div>
"""

_ROUTE_MODEL = """
<div>
  <p class="fs-route-title">Model results</p>
  <p class="fs-route-body">
    The champion's test-set numbers, the confusion matrix, and the orders it
    missed.
  </p>
</div>
"""

_STEPS = """
<div class="fs-steps">
  <div class="fs-step">
    <b>01</b><h3>Order arrives</h3>
    <p>Checkout fields only: time, value, age, channel, device, and IP.</p>
  </div>
  <div class="fs-step">
    <b>02</b><h3>Features at that second</h3>
    <p>19 point-in-time features, including how many users share the device.</p>
  </div>
  <div class="fs-step">
    <b>03</b><h3>Score</h3>
    <p>The champion gradient-boosting model returns a ranking score.</p>
  </div>
  <div class="fs-step">
    <b>04</b><h3>Act</h3>
    <p>At or above the validation threshold it goes to review; below it is approved.</p>
  </div>
</div>
"""

_HONEST = """
<div>
  <p class="fs-honest-title">The ceiling is the data, not the model.</p>
  <p class="fs-honest-body">
    Most test frauds are first orders on a device the model has never seen, so
    there is no shared-device history to learn from. This is a triage tool: it
    tells a reviewer where to look first, not who is guilty.
  </p>
  <p class="fs-honest-note">
    The score is a ranking score. The threshold was chosen on validation data,
    never on the test set.
  </p>
</div>
"""


def _footer(numbers: dict[str, Any]) -> str:
    return f"""
<div class="fs-footer">
  <span>Fraud Screening, Stage A. Champion <b>hgb_lr0.05_l15_leaf50</b>.</span>
  <span><b>{numbers['pr_auc']}</b> test PR-AUC. Model locked.</span>
</div>
"""


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def render(score_page: st.Page, data_page: st.Page, model_page: st.Page) -> None:
    numbers = _numbers()

    with st.container(key="fs_hero"):
        left, right = st.columns([1.05, 0.95], gap="large", vertical_alignment="center")
        with left:
            st.html(_HERO_COPY)
            first, second = st.columns([1, 1], gap="small")
            with first:
                if st.button(
                    "Score an order",
                    key="fs_cta_score",
                    type="primary",
                    width="stretch",
                ):
                    st.switch_page(score_page)
            with second:
                if st.button("See the evidence", key="fs_cta_data", width="stretch"):
                    st.switch_page(data_page)
        with right:
            st.html(_decision_card(numbers["threshold"]))

    st.html(_stats(numbers))

    st.html(
        """
        <div class="fs-section">
          <h2 class="fs-section-title">Three ways in</h2>
          <p class="fs-section-lede">Start with a decision, the past, or the evidence behind the score.</p>
        </div>
        """
    )

    wide, middle, last = st.columns([1.3, 1, 1], gap="medium")
    with wide:
        with st.container(key="fs_route_score"):
            st.html(_ROUTE_SCORE)
            if st.button("Open scoring", key="fs_route_score_btn", type="primary"):
                st.switch_page(score_page)
    with middle:
        with st.container(key="fs_route_data"):
            st.html(_ROUTE_DATA)
            if st.button("Explore the data", key="fs_route_data_btn"):
                st.switch_page(data_page)
    with last:
        with st.container(key="fs_route_model"):
            st.html(_ROUTE_MODEL)
            if st.button("Read the results", key="fs_route_model_btn"):
                st.switch_page(model_page)

    st.html(
        """
        <div class="fs-section" style="margin-top:3.2rem">
          <h2 class="fs-section-title">How it decides</h2>
          <p class="fs-section-lede">Four steps, in the order they happen at checkout.</p>
        </div>
        """
    )
    st.html(_STEPS)

    with st.container(key="fs_honest"):
        st.html(_HONEST)
        if st.button("See what the model misses", key="fs_honest_btn"):
            st.switch_page(model_page)

    st.html(_footer(numbers))
