"""Landing page for the Stage A app.

The visual language is the "signal field" direction: a deep-pine hero with a
live triage console, a proof-strip ledger, a device-sharing diagram, one large
product frame, a four-stage timeline, and a full-bleed close.

Streamlit renders the page shell and native calls to action. Test metrics and
historical queue examples come from the committed dashboard snapshot. The hero
console and device-sharing diagram are clearly labeled illustrations. No
JavaScript or new dependencies are required.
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
    pr_auc = metrics.get("pr_auc")
    threshold = model.get("threshold")

    dataset_orders = overview.get("orders")
    dataset_fraud_rate = overview.get("fraud_rate")
    threshold_value = (
        float(threshold)
        if isinstance(threshold, (int, float)) and 0 <= float(threshold) <= 1
        else None
    )

    return {
        "orders": f"{int(dataset_orders):,}" if isinstance(dataset_orders, (int, float)) else "—",
        "fraud_rate": f"{float(dataset_fraud_rate) * 100:.2f}%" if isinstance(dataset_fraud_rate, (int, float)) else "—",
        "pr_auc": f"{float(pr_auc):.4f}" if isinstance(pr_auc, (int, float)) else "—",
        "threshold": f"{threshold_value:.3f}" if threshold_value is not None else "—",
        "threshold_value": threshold_value,
    }


def _flagged(limit: int = 3) -> list[dict[str, Any]]:
    rows = (_snapshot().get("model") or {}).get("flagged_rows") or []
    return rows[:limit]


def _hero() -> str:
    return """
<div class="sf-hero-copy">
  <div class="sf-eyebrow"><span class="sf-example-dot"></span><span>Order fraud triage</span></div>
  <h1 class="sf-display">Every order scored. Only the risky ones reach review.</h1>
  <p class="sf-lede">
    Submit checkout data to rank orders for review, so a small team can focus on
    the highest-risk queue instead of reading every order. A reviewer makes the final decision.
  </p>
</div>
"""


def _triage_row(order: str, time: str, score: float, reason: str, *, threshold: float) -> str:
    risk = score >= threshold
    chip = "sf-chip-risk" if risk else "sf-chip-ok"
    meter = "sf-meter-risk" if risk else "sf-meter-ok"
    label = "Review" if risk else "Approve"
    width = min(max(score * 100, 0), 100)
    return f"""
<div class="sf-triage-row" data-hero-status="{'review' if risk else 'approve'}">
  <div class="sf-row-top">
    <div class="sf-row-id">
      <span class="sf-order">{order}</span>
      <span class="sf-time">{time}</span>
    </div>
    <div class="sf-row-end">
      <span class="sf-score">{score:.3f}</span>
      <span class="sf-chip {chip}">{label}</span>
    </div>
  </div>
  <div class="sf-meter" role="meter" aria-label="Illustrative risk score" aria-valuemin="0" aria-valuemax="1" aria-valuenow="{score:.3f}" aria-valuetext="{score:.3f}; {label} at cutoff {threshold:.3f}">
    <span class="sf-meter-fill {meter}" style="width: {width:.1f}%"></span>
    <span class="sf-threshold" style="left: {threshold * 100:.1f}%" aria-hidden="true"></span>
  </div>
  <span class="sf-reason">{reason}</span>
</div>
"""


def _console(threshold: float | None) -> str:
    # Keep the mock rows useful when the dashboard snapshot is absent while
    # making it clear that these are illustrative scores, not live orders.
    demo_threshold = threshold if threshold is not None else 0.511358
    threshold_label = f"{threshold:.3f}" if threshold is not None else "unavailable"
    rows = "".join(
        [
            _triage_row("184,220", "17:09:36", 0.999, "device shared by 4 accounts", threshold=demo_threshold),
            _triage_row("184,222", "Mar 5, 14:31", 0.781, "new device, proxy IP", threshold=demo_threshold),
            _triage_row("184,221", "Mar 5, 14:30", 0.240, "known device, 4-day gap", threshold=demo_threshold),
        ]
    )
    return f"""
<div class="sf-console">
  <div class="sf-console-head">
    <div class="sf-live"><span class="sf-example-dot"></span>Illustrative triage</div>
    <div class="sf-filter-group" role="group" aria-label="Filter illustrative triage rows">
      <button type="button" class="sf-filter-btn is-active" data-hero-filter="all" aria-pressed="true">All (3)</button>
      <button type="button" class="sf-filter-btn" data-hero-filter="review" aria-pressed="false">Review only (2)</button>
    </div>
  </div>
  <div class="sf-signal-strip" aria-label="Illustrative order sequence">
    <span>184,218</span>
    <span>184,219</span>
    <span class="sf-signal-mark"><span class="sf-signal-dot"></span>184,220</span>
    <span>184,221</span>
    <span class="sf-signal-mark"><span class="sf-signal-dot"></span>184,222</span>
    <span>184,223</span>
  </div>
  <div class="sf-console-rows">{rows}</div>
  <div class="sf-console-foot">
    <span>Example cutoff {threshold_label} · illustrative scores, not live order data</span>
    <span class="sf-loud-text">19 point-in-time features</span>
  </div>
</div>
"""


def _proof(numbers: dict[str, Any]) -> str:
    return f"""
<div class="sf-proof-grid" role="group" aria-label="Project and model metrics">
  <div class="sf-proof-item">
    <span class="sf-proof-value">{numbers['orders']}</span>
    <span class="sf-proof-label">orders scored</span>
  </div>
  <div class="sf-proof-item is-risk">
    <span class="sf-proof-value">{numbers['fraud_rate']}</span>
    <span class="sf-proof-label">fraud rate</span>
  </div>
  <div class="sf-proof-item is-loud">
    <span class="sf-proof-value">{numbers['pr_auc']}</span>
    <span class="sf-proof-label">test PR-AUC</span>
  </div>
  <div class="sf-proof-item">
    <span class="sf-proof-value">{numbers['threshold']}</span>
    <span class="sf-proof-label">review cutoff</span>
  </div>
</div>
"""


def _capabilities(threshold: str) -> str:
    return f"""
<div class="sf-section">
  <div class="sf-section-inner">
    <div class="sf-caps">
    <div class="sf-cap-panel">
      <div class="sf-cap-intro">
        <h2 class="sf-cap-title">One device, four accounts.</h2>
        <p class="sf-example-note">Illustrative example · not live customer data</p>
        <p class="sf-body">
          Users per device and per IP are counted chronologically, so shared
          hardware can surface before a loss.
        </p>
      </div>

      <div class="sf-device-graph">
        <div class="sf-device-grid">
          <div class="sf-device-node">
            <span class="sf-device-label">Device hash</span>
            <span class="sf-device-id">example-device</span>
            <span class="sf-device-sub">4 distinct users</span>
          </div>

          <div class="sf-device-lines" aria-hidden="true">
            <svg viewBox="0 0 80 144" fill="none">
              <path d="M0 72 H28 M28 18 V126 M28 18 H80 M28 54 H80 M28 90 H80"
                    stroke="#DCE2DE" stroke-width="1.25"></path>
              <path d="M28 126 H80" stroke="#C8402C" stroke-width="1.5"></path>
              <circle cx="28" cy="72" r="3.5" fill="#D2F841" stroke="#0E1B18" stroke-width="1"></circle>
            </svg>
          </div>

          <div class="sf-accounts">
            <div class="sf-account">
              <span>User 01</span><span>Mar 1, 09:12</span>
            </div>
            <div class="sf-account">
              <span>User 02</span><span>Mar 3, 18:44</span>
            </div>
            <div class="sf-account">
              <span>User 03</span><span>Mar 5, 11:05</span>
            </div>
            <div class="sf-account is-active">
              <span>User 04</span><span class="sf-account-label">Review</span>
            </div>
          </div>
        </div>

        <div class="sf-readout">
          <span>Fourth user on example-device, score 0.999 ≥ {threshold}</span>
          <span class="sf-readout-status">Review</span>
        </div>
      </div>
    </div>

    <div class="sf-cap-ledger">
      <div class="sf-ledger-item">
        <p class="sf-cap-title">Point-in-time by construction</p>
        <p class="sf-body">Historical features use only information available by purchase time. Live sharing counts require transaction history.</p>
      </div>
      <div class="sf-ledger-item">
        <p class="sf-cap-title">Capacity-aware evaluation</p>
        <p class="sf-body">Models are compared at the review volume a team can actually handle, not on accuracy alone.</p>
      </div>
      <div class="sf-ledger-item">
        <p class="sf-cap-title">One frozen champion</p>
        <p class="sf-body">The saved gradient-boosting model uses a threshold selected on validation data.</p>
      </div>
    </div>
    </div>
  </div>
</div>
"""


def _queue_rows(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return '<div class="sf-queue-row"><span class="sf-body">No rows in the snapshot</span></div>'
    parts = []
    for index, row in enumerate(rows):
        score = float(row.get("risk_score", 0))
        active = " is-active" if index == 0 else ""
        parts.append(
            f"""
<div class="sf-queue-row{active}">
  <div class="sf-queue-main">
    <span class="sf-order">{int(row.get('transaction_id', 0)):,}</span>
    <span class="sf-time">rank #{index + 1}</span>
  </div>
  <span class="sf-queue-reason">flagged above threshold by the champion</span>
  <div class="sf-queue-end">
    <span class="sf-score">{score:.3f}</span>
    <span class="sf-chip sf-chip-risk">Review</span>
  </div>
</div>
"""
        )
    return "".join(parts)


def _table_rows(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return '<tr><td colspan="3">No rows in the snapshot</td></tr>'
    parts = []
    for index, row in enumerate(rows):
        score = float(row.get("risk_score", 0))
        active = ' class="is-active"' if index == 0 else ""
        parts.append(
            f"""
<tr{active}>
  <td>{int(row.get('transaction_id', 0)):,}</td>
  <td class="is-risk">{score:.3f}</td>
  <td><span class="sf-chip sf-chip-risk">Review</span></td>
</tr>
"""
        )
    return "".join(parts)


def _overview(rows: list[dict[str, Any]], threshold: str) -> str:
    first = rows[0] if rows else {}
    first_id = f"{int(first.get('transaction_id', 0)):,}" if first else "—"
    first_score = f"{float(first.get('risk_score', 0)):.3f}" if first else "—"
    inspector_copy = (
        f"Historical test order {first_id} is above the saved cutoff."
        if first
        else "No test-set orders are available in the snapshot."
    )
    decision_copy = (
        f"{first_score} ≥ {threshold}, Review" if first else "Review queue unavailable"
    )
    return f"""
<div class="sf-overview">
  <div class="sf-overview-inner">
   <div class="sf-overview-head">
    <h2 class="sf-section-title">A queue a reviewer can finish.</h2>
    <div class="sf-annotations">
      <span class="sf-annotation">Ranked by risk</span>
      <span class="sf-annotation">Plain-language reasons</span>
      <span class="sf-annotation">Same score in batch and single-order</span>
    </div>
   </div>

  <div class="sf-product-frame">
    <div class="sf-frame-head">
      <div class="sf-frame-title">Historical test-set review queue</div>
      <span class="sf-frame-meta">Threshold {threshold}</span>
    </div>

    <div class="sf-frame-grid">
      <div class="sf-queue">{_queue_rows(rows)}</div>

      <div>
        <table class="sf-table">
          <thead>
            <tr><th>Order</th><th>Score</th><th style="text-align:right">Decision</th></tr>
          </thead>
          <tbody>{_table_rows(rows)}</tbody>
        </table>
        <div class="sf-frame-foot">Historical test examples. Scores rank orders; they are not calibrated probabilities.</div>
      </div>
    </div>

    <div class="sf-inspector">
      <span>{inspector_copy}</span>
      <span class="sf-inspector-decision">{decision_copy}</span>
    </div>
   </div>
  </div>
</div>
"""


def _step(number: str, title: str, copy: str, *, active: bool = False) -> str:
    marker = f'<div class="sf-step-marker">{number}</div>'
    return f"""
<div class="sf-step{' is-active' if active else ''}">
  {marker}
  <div class="sf-step-body">
    <p class="sf-step-title">{title}</p>
    <p class="sf-step-copy">{copy}</p>
  </div>
</div>
"""


def _how() -> str:
    steps = "".join(
        [
            _step("01", "Order arrives", "Checkout fields only: time, value, age, channel, device, and IP.", active=True),
            _step("02", "Features at that second", "19 point-in-time features, including users per device and per IP."),
            _step("03", "Score", "The champion gradient-boosting model returns a ranking score."),
            _step("04", "Act", "At or above the threshold it goes to review; below it is approved."),
        ]
    )
    return f"""
<div class="sf-how">
  <div class="sf-how-inner">
    <div class="sf-section-intro">
      <h2 class="sf-section-title">From checkout fields to a review decision.</h2>
      <p class="sf-section-copy">The same sequence powers a single order or an uploaded batch.</p>
    </div>
    <div class="sf-timeline">{steps}</div>
    <div class="sf-payload">
      <span><span class="sf-payload-stage">Example input</span> order fields → point-in-time features → risk score → review decision</span>
      <span class="sf-payload-hint">Use Order Screening to score an order or CSV batch.</span>
    </div>
  </div>
</div>
"""


def _cta_strip() -> str:
    return """
<div class="sf-cta-strip">
  <span class="sf-cta-label">Illustrative order sequence</span>
  <span>184,226 14:33:19</span>
  <span>184,227 14:34:02</span>
  <span>184,228 14:34:48</span>
  <span class="sf-signal-mark"><span class="sf-signal-dot"></span>184,229 14:35:11</span>
  <span>184,230 14:36:04</span>
  <span>184,231 14:36:40</span>
  <span>184,232 14:37:15</span>
  <span>184,233 14:38:01</span>
</div>
"""


def _cta_copy() -> str:
    return """
<div>
  <h2 class="sf-cta-title">Start with one order.</h2>
  <p class="sf-cta-copy">
    The single-order form needs no file and no setup. See the score and the flag
    before you upload a batch.
  </p>
</div>
"""


def _footer_brand() -> str:
    return """
<div class="sf-footer-brand">
  <span class="sf-footer-name">Fraud Screening</span>
  <span class="sf-footer-meta">Stage A. Champion model <span class="sf-mono">hgb_lr0.05_l15_leaf50</span>.</span>
</div>
"""


def _install_scroll_reveals() -> None:
    """Trigger CSS reveals as landing-page sections enter the viewport."""
    st.html(
        """
<script>
(() => {
  const selectors = [
    ".sf-section", ".sf-overview", ".sf-how", ".sf-console",
    ".sf-proof-item", ".sf-section-intro", ".sf-cap-panel",
    ".sf-ledger-item", ".sf-overview-head", ".sf-product-frame",
    ".sf-queue-row", ".sf-step", ".sf-payload", ".sf-cta-copy"
  ].join(",");
  const targets = Array.from(document.querySelectorAll(selectors));
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!reduceMotion && targets.length > 0 && "IntersectionObserver" in window) {
    const siblingGroups = new Map();
    targets.forEach((target) => {
      const parent = target.parentElement;
      if (!siblingGroups.has(parent)) siblingGroups.set(parent, []);
      siblingGroups.get(parent).push(target);
      target.classList.add("sf-scroll-pending");
    });

    siblingGroups.forEach((siblings) => {
      if (siblings.length < 2) return;
      siblings.forEach((target, index) => {
        target.style.setProperty("--sf-reveal-delay", `${Math.min(index, 3) * 85}ms`);
      });
    });

    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("sf-scroll-visible");
        observer.unobserve(entry.target);
      });
    }, { threshold: 0.08, rootMargin: "0px 0px -5% 0px" });

    targets.forEach((target) => observer.observe(target));
  }

  document.querySelectorAll(".sf-console [data-hero-filter]").forEach((button) => {
    button.addEventListener("click", () => {
      const reviewOnly = button.dataset.heroFilter === "review";
      document.querySelectorAll(".sf-console [data-hero-filter]").forEach((control) => {
        const selected = control === button;
        control.classList.toggle("is-active", selected);
        control.setAttribute("aria-pressed", String(selected));
      });
      document.querySelectorAll(".sf-console .sf-triage-row").forEach((row) => {
        row.hidden = reviewOnly && row.dataset.heroStatus !== "review";
      });
    });
  });
})();
</script>
        """,
        unsafe_allow_javascript=True,
    )


def render(score_page: st.Page, data_page: st.Page, model_page: st.Page) -> None:
    numbers = _numbers()
    rows = _flagged(3)

    with st.container(key="sf_hero"):
        left, right = st.columns([7, 5], gap="large", vertical_alignment="center")
        with left:
            st.html(_hero())
            with st.container(key="sf_hero_actions"):
                if st.button("Score an order", key="sf_score", type="primary"):
                    st.switch_page(score_page)
                if st.button("See model results", key="sf_model", type="secondary"):
                    st.switch_page(model_page)
        with right:
            st.html(_console(numbers["threshold_value"]))
        st.html(_proof(numbers))

    st.html(_capabilities(numbers["threshold"]))
    st.html(_overview(rows, numbers["threshold"]))
    st.html(_how())

    with st.container(key="sf_cta"):
        st.html(_cta_strip())
        cta_left, cta_right = st.columns([7, 5], gap="large", vertical_alignment="center")
        with cta_left:
            st.html(_cta_copy())
        with cta_right:
            with st.container(key="sf_cta_btn"):
                if st.button("Open scoring", key="sf_open", type="primary"):
                    st.switch_page(score_page)

    with st.container(key="sf_footer"):
        brand_col, links_col = st.columns([1.1, 2], gap="large", vertical_alignment="center")
        with brand_col:
            st.html(_footer_brand())
        with links_col:
            first, second, third = st.columns(3, gap="small")
            with first:
                st.page_link(score_page, label="Order Screening")
            with second:
                st.page_link(data_page, label="Historical Overview")
            with third:
                st.page_link(model_page, label="Model Results")

    _install_scroll_reveals()
