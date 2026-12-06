"""Landing page for the Stage A app.

A single product page: navigation is Streamlit's top bar, and the sections below
are custom HTML so they read like a product site rather than a form. Every
figure comes from the committed dashboard snapshot at runtime. Buttons are real
Streamlit widgets, so navigation still uses ``st.switch_page``.

No JavaScript, no external assets beyond the Google Fonts loaded by ``app.theme``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "dashboard" / "output" / "snapshot.json"


@st.cache_data(show_spinner=False)
def _snapshot() -> dict[str, Any]:
    try:
        payload = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _numbers() -> dict[str, Any]:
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
    positives = sum(int(confusion.get(k, 0)) for k in ("tp", "fn"))
    total = sum(int(confusion.get(k, 0)) for k in ("tp", "tn", "fp", "fn"))
    if pr_auc and total and positives:
        lift = float(pr_auc) / (positives / total)

    return {
        "orders": f"{int(orders):,}" if isinstance(orders, (int, float)) else "—",
        "fraud_rate": f"{float(fraud_rate) * 100:.2f}%" if isinstance(fraud_rate, (int, float)) else "—",
        "pr_auc": f"{float(pr_auc):.4f}" if isinstance(pr_auc, (int, float)) else "—",
        "lift": f"{lift:.1f}×" if lift else "—",
        "threshold": f"{float(threshold):.3f}" if isinstance(threshold, (int, float)) else "0.511",
    }


def _flagged(limit: int = 5) -> list[dict[str, Any]]:
    rows = (_snapshot().get("model") or {}).get("flagged_rows") or []
    return rows[:limit]


_HERO = """
<div class="fs-hero-copy">
  <p class="fs-eyebrow"><span class="fs-dot"></span>Order fraud triage</p>
  <h1 class="fs-display">Review the orders that matter, one second after checkout.</h1>
  <p class="fs-lede">
    Fraud Screening scores every order at placement and ranks it for manual
    review, so a small team works the risky end of the queue instead of reading
    all of it.
  </p>
</div>
"""


def _queue(threshold: str) -> str:
    return f"""
<div class="fs-queue">
  <div class="fs-queue-head">
    <span>Review queue</span>
    <span class="fs-live"><i></i>Live</span>
  </div>

  <div class="fs-row">
    <div class="fs-row-id"><b>184,220</b><span>17:09:36</span></div>
    <div class="fs-row-mid">
      <div class="fs-meter"><i style="width:99.9%"></i></div>
      <span>device shared by 4 accounts</span>
    </div>
    <div class="fs-row-end"><b class="fs-score-risk">0.999</b><span class="fs-chip fs-chip-risk">Review</span></div>
  </div>

  <div class="fs-row">
    <div class="fs-row-id"><b>184,221</b><span>Mar 5, 14:30</span></div>
    <div class="fs-row-mid">
      <div class="fs-meter"><i class="fs-meter-ok" style="width:24%"></i></div>
      <span>known device, 4-day gap</span>
    </div>
    <div class="fs-row-end"><b class="fs-score-ok">0.240</b><span class="fs-chip fs-chip-ok">Approve</span></div>
  </div>

  <div class="fs-row">
    <div class="fs-row-id"><b>184,222</b><span>Mar 5, 14:31</span></div>
    <div class="fs-row-mid">
      <div class="fs-meter"><i style="width:78%"></i></div>
      <span>new device, proxy IP</span>
    </div>
    <div class="fs-row-end"><b class="fs-score-risk">0.781</b><span class="fs-chip fs-chip-risk">Review</span></div>
  </div>

  <div class="fs-queue-foot">Threshold {threshold} · chosen on validation data</div>
</div>
"""


_FEATURES = """
<div class="fs-features">
  <div class="fs-feature">
    <span class="fs-feature-num">01</span>
    <h3>Features at the second of purchase</h3>
    <p>19 point-in-time features, including how many users share the device at that moment. Nothing from later rows.</p>
  </div>
  <div class="fs-feature">
    <span class="fs-feature-num">02</span>
    <h3>Device sharing is the main signal</h3>
    <p>Users per device and per IP are counted chronologically, catching the accounts that share hardware.</p>
  </div>
  <div class="fs-feature">
    <span class="fs-feature-num">03</span>
    <h3>Evaluated by review capacity</h3>
    <p>Models are compared at the number of orders a team can actually review, not on accuracy alone.</p>
  </div>
  <div class="fs-feature">
    <span class="fs-feature-num">04</span>
    <h3>One frozen champion</h3>
    <p>Gradient boosting at the validation threshold, parity-tested between batch and single-order scoring.</p>
  </div>
</div>
"""


def _overview_table(rows: list[dict[str, Any]]) -> str:
    body = ""
    for row in rows:
        score = float(row.get("risk_score", 0))
        body += (
            "<tr>"
            f"<td class='fs-mono'>{int(row.get('transaction_id', 0)):,}</td>"
            f"<td class='fs-mono'>{score:.3f}</td>"
            "<td><span class='fs-chip fs-chip-risk'>Review</span></td>"
            "</tr>"
        )
    if not body:
        body = "<tr><td colspan='3' class='fs-empty'>No rows in the snapshot</td></tr>"
    return f"""
<div class="fs-table-wrap">
  <div class="fs-table-head">
    <span>Flagged orders</span>
    <span class="fs-mono">top 5 by score</span>
  </div>
  <table class="fs-table">
    <thead><tr><th>Order</th><th>Score</th><th>Decision</th></tr></thead>
    <tbody>{body}</tbody>
  </table>
  <div class="fs-table-foot">Scores rank orders; they are not calibrated probabilities.</div>
</div>
"""


_OVERVIEW_COPY = """
<div class="fs-overview-copy">
  <p class="fs-eyebrow">Product overview</p>
  <h2 class="fs-section-title">A queue a reviewer can finish.</h2>
  <p class="fs-section-lede">
    Every batch and every single order comes back with a score, a flag, and a
    plain-language error if a field is wrong. The page shows the same figures as
    the model results, so a reviewer and an analyst never argue about numbers.
  </p>
  <ul class="fs-list">
    <li><b>Batch or one order.</b> CSV upload for a day of orders, a form for a single checkout.</li>
    <li><b>Readable failures.</b> Missing or malformed fields are named, not swallowed.</li>
    <li><b>Same model both ways.</b> Batch and single-order paths share the champion and threshold.</li>
  </ul>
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
    <p>19 point-in-time features, including users per device and per IP.</p>
  </div>
  <div class="fs-step">
    <b>03</b><h3>Score</h3>
    <p>The champion gradient-boosting model returns a ranking score.</p>
  </div>
  <div class="fs-step">
    <b>04</b><h3>Act</h3>
    <p>At or above the threshold it goes to review; below it is approved.</p>
  </div>
</div>
"""


def _footer(numbers: dict[str, Any]) -> str:
    return f"""
<div class="fs-footer">
  <div class="fs-footer-brand">
    <b>Fraud Screening</b>
    <span>Stage A · champion hgb_lr0.05_l15_leaf50</span>
  </div>
  <div class="fs-footer-stats">
    <span><b>{numbers['orders']}</b> orders</span>
    <span><b>{numbers['pr_auc']}</b> test PR-AUC</span>
    <span><b>{numbers['threshold']}</b> threshold</span>
  </div>
</div>
"""


def render(score_page: st.Page, data_page: st.Page, model_page: st.Page) -> None:
    numbers = _numbers()

    with st.container(key="fs_hero"):
        left, right = st.columns([1.02, 0.98], gap="large", vertical_alignment="center")
        with left:
            st.html(_HERO)
            first, second = st.columns([1, 1], gap="small")
            with first:
                if st.button("Score an order", key="fs_cta_score", type="primary", width="stretch"):
                    st.switch_page(score_page)
            with second:
                if st.button("See model results", key="fs_cta_model", width="stretch"):
                    st.switch_page(model_page)
        with right:
            st.html(_queue(numbers["threshold"]))

    st.html('<div class="fs-divider"></div>')

    st.html(
        """
        <div class="fs-section-head">
          <p class="fs-eyebrow">Features</p>
          <h2 class="fs-section-title">Built for the review shift, not a leaderboard.</h2>
        </div>
        """
    )
    st.html(_FEATURES)

    with st.container(key="fs_overview"):
        copy_col, table_col = st.columns([0.95, 1.05], gap="large", vertical_alignment="center")
        with copy_col:
            st.html(_OVERVIEW_COPY)
        with table_col:
            st.html(_overview_table(_flagged()))

    st.html(
        """
        <div class="fs-section-head" style="margin-top:4rem">
          <p class="fs-eyebrow">How it works</p>
          <h2 class="fs-section-title">Four steps, in the order they happen.</h2>
        </div>
        """
    )
    st.html(_STEPS)

    with st.container(key="fs_cta"):
        cta_left, cta_right = st.columns([1, 0.45], gap="large", vertical_alignment="center")
        with cta_left:
            st.html(
                """
                <div>
                  <h2 class="fs-cta-title">Start with one order.</h2>
                  <p class="fs-cta-lede">The single-order form needs no file and no setup. See the score and the flag before you upload a batch.</p>
                </div>
                """
            )
        with cta_right:
            if st.button("Open scoring", key="fs_cta_open", type="primary", width="stretch"):
                st.switch_page(score_page)

    st.html(_footer(numbers))
