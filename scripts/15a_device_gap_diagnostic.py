"""
Script: 15a_device_gap_diagnostic.py
Task: review-time lookahead feasibility check (instructor follow-up).

Question: if a fraud reviewer looks at an order H hours *after* it was placed,
how much new device/IP evidence would exist? That only helps if orders on the
same device/IP recur quickly. This script measures the actual time gaps.

Read-only. It never writes to data/, models/, or features.csv. It writes the
report to docs/device_gap_diagnostic.md so every number in that document is
produced by this run.

Run from the project root:

    python scripts/15a_device_gap_diagnostic.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import DOCS_DIR, TRANSACTIONS_MERGED
from src.diagnostics import cohort_flags

HOUR = 3600.0
DAY = 86400.0


def _fmt_duration(hours: float) -> str:
    """Human-readable duration from hours."""
    if not np.isfinite(hours):
        return "n/a"
    if hours < 1:
        return f"{hours * 60:.0f} min"
    if hours < 48:
        return f"{hours:.1f} h"
    return f"{hours / 24:.1f} d"


def _pair_table(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """Consecutive same-``key`` pairs, ordered by (purchase_time, transaction_id)."""
    ordered = cast(
        pd.DataFrame,
        frame.sort_values(by=["purchase_time", "transaction_id"]).copy(),
    )
    grouped = ordered.groupby(key, sort=False)
    ordered["next_time"] = grouped["purchase_time"].shift(-1)
    ordered["next_class"] = grouped["class"].shift(-1)
    ordered["next_transaction_id"] = grouped["transaction_id"].shift(-1)
    pairs = cast(pd.DataFrame, ordered.loc[ordered["next_time"].notna()].copy())
    pairs["gap_seconds"] = (
        cast(pd.Series, pairs["next_time"] - pairs["purchase_time"]).dt.total_seconds()
    )
    return cast(pd.DataFrame, pairs)


def _stats(frame: pd.DataFrame, key: str, label: str, cohort_mask: pd.Series) -> dict:
    """Gap distribution and pair fraud rates for one key."""
    f = cast(pd.DataFrame, frame.loc[cohort_mask].copy())
    sizes = cast(pd.Series, f.groupby(key).size())
    pairs = _pair_table(cast(pd.DataFrame, f), key)

    gaps = cast(pd.Series, pairs["gap_seconds"]).to_numpy()
    gaps_h = gaps / HOUR
    return {
        "label": label,
        "rows": len(f),
        "groups": int(cast(pd.Series, f[key]).nunique()),
        "groups_2plus": int((sizes >= 2).sum()),
        "pairs": len(pairs),
        "min_h": float(np.min(gaps_h)) if len(gaps_h) else np.nan,
        "p25_h": float(np.percentile(gaps_h, 25)) if len(gaps_h) else np.nan,
        "median_h": float(np.median(gaps_h)) if len(gaps_h) else np.nan,
        "p75_h": float(np.percentile(gaps_h, 75)) if len(gaps_h) else np.nan,
        "max_h": float(np.max(gaps_h)) if len(gaps_h) else np.nan,
        "share_1h": float((gaps <= HOUR).mean()) if len(gaps) else np.nan,
        "share_24h": float((gaps <= DAY).mean()) if len(gaps) else np.nan,
        "share_48h": float((gaps <= 2 * DAY).mean()) if len(gaps) else np.nan,
        "share_7d": float((gaps <= 7 * DAY).mean()) if len(gaps) else np.nan,
        "share_30d": float((gaps <= 30 * DAY).mean()) if len(gaps) else np.nan,
        "first_fraud_rate": float(pairs["class"].mean()) if len(pairs) else np.nan,
        "second_fraud_rate": float(pairs["next_class"].mean()) if len(pairs) else np.nan,
        "base_rate": float(f["class"].mean()) if len(f) else np.nan,
    }


def main() -> None:
    tx = pd.read_csv(TRANSACTIONS_MERGED)
    tx["purchase_time"] = pd.to_datetime(tx["purchase_time"], utc=True, errors="coerce")
    tx["signup_time"] = pd.to_datetime(tx["signup_time"], utc=True, errors="coerce")
    tx = tx.sort_values("purchase_time").reset_index(drop=True)

    flags = cohort_flags(tx)
    burst = flags["is_instant_purchase"].eq(1)
    echo_device = flags["device_in_burst"].eq(1)
    echo_ip = flags["ip_in_burst"].eq(1)

    # Exclude the burst itself and the ordinary rows that reuse a burst device/IP.
    clean_device = ~(burst | echo_device)
    clean_ip = ~(burst | echo_ip | echo_device)

    print(f"rows total {len(tx):,} | burst {int(burst.sum()):,} | "
          f"device echo {int(echo_device.sum()):,} | ip echo {int(echo_ip.sum()):,}")

    dev = _stats(tx, "device_id", "device", clean_device)
    ip = _stats(tx, "ip_int", "ip", clean_ip)

    rows = [dev, ip]
    table = pd.DataFrame(rows)

    # ── render the report ─────────────────────────────────────────────────────
    def pct(value: float) -> str:
        return "n/a" if not np.isfinite(value) else f"{100 * value:.2f}%"

    def num(value: float) -> str:
        return "n/a" if not np.isfinite(value) else f"{value:,.0f}"

    def render(cohort: dict) -> str:
        return "\n".join([
            f"| Group | {cohort['label']} |",
            "|---|---:|",
            f"| Rows after excluding burst and burst-device rows | {cohort['rows']:,} |",
            f"| Distinct groups | {cohort['groups']:,} |",
            f"| Groups with 2+ orders | {cohort['groups_2plus']:,} |",
            f"| Consecutive pairs | {cohort['pairs']:,} |",
            f"| Gap min | {_fmt_duration(cohort['min_h'])} |",
            f"| Gap p25 | {_fmt_duration(cohort['p25_h'])} |",
            f"| Gap median | {_fmt_duration(cohort['median_h'])} |",
            f"| Gap p75 | {_fmt_duration(cohort['p75_h'])} |",
            f"| Gap max | {_fmt_duration(cohort['max_h'])} |",
            f"| Share of pairs with gap ≤ 1 h | {pct(cohort['share_1h'])} |",
            f"| Share of pairs with gap ≤ 24 h | {pct(cohort['share_24h'])} |",
            f"| Share of pairs with gap ≤ 48 h | {pct(cohort['share_48h'])} |",
            f"| Share of pairs with gap ≤ 7 d | {pct(cohort['share_7d'])} |",
            f"| Share of pairs with gap ≤ 30 d | {pct(cohort['share_30d'])} |",
            f"| Fraud rate, first order of the pair | {pct(cohort['first_fraud_rate'])} |",
            f"| Fraud rate, second order of the pair | {pct(cohort['second_fraud_rate'])} |",
            f"| Fraud rate of all rows in this cohort | {pct(cohort['base_rate'])} |",
        ])

    # Decision rule from the task: near-base first-order fraud AND mostly >30 d gaps.
    first_near_base = abs(dev["first_fraud_rate"] - dev["base_rate"]) < 0.01
    mostly_over_30d = (dev["share_30d"] < 0.50) if np.isfinite(dev["share_30d"]) else True
    stop = bool(first_near_base and mostly_over_30d)

    if dev["pairs"] == 0:
        verdict = "No device has a second order outside the burst, so lookahead cannot help."
    elif stop:
        verdict = (
            "No — lookahead windows do not look worthwhile. Orders on the same device are "
            f"mostly more than 30 days apart (only {pct(dev['share_30d'])} of pairs are within 30 d, "
            f"median {_fmt_duration(dev['median_h'])}), and the first order of a pair is no more "
            f"fraudulent than the base rate ({pct(dev['first_fraud_rate'])} vs {pct(dev['base_rate'])}). "
            "A reviewer waiting H hours would rarely see a second order, and its arrival does not "
            "mark the first as fraudulent."
        )
    else:
        verdict = (
            "Yes — lookahead may be worth testing. Either the first order of a device pair is "
            f"materially more fraudulent than the base rate ({pct(dev['first_fraud_rate'])} vs "
            f"{pct(dev['base_rate'])}), or a meaningful share of pairs recur inside 30 days "
            f"({pct(dev['share_30d'])}). Task 2 should measure whether that helps."
        )

    device_count = tx.groupby("device_id").size()
    ip_count = tx.groupby("ip_int").size()

    report = f"""# Device Time-Gap Diagnostic

_Owner: Dev A (instructor follow-up). Branch: `Test_new`._
_Generated by `scripts/15a_device_gap_diagnostic.py` — every number below comes from that run._

> **Status: read-only feasibility check.** Nothing here changes `features.csv`,
> `models/`, the champion, or Contracts C1–C8.

## Question

The champion counts device/IP sharing only up to the order's own timestamp. Could a
reviewer gain signal by waiting H hours and re-counting? Only if the same device/IP
places another order soon after, and if the earlier order is unusually fraudulent.

## Method

- Source: `data/processed/transactions_merged.csv` ({len(tx):,} rows).
- Excluded the January-2015 burst (`src.diagnostics.instant_purchase_flag`) **and** ordinary
  rows that reuse a burst device / IP (`cohort_flags`), because those are generator artifacts.
- Consecutive pairs are ordered by `(purchase_time, transaction_id)`.
- A pair is (first order, next order on the same device/IP). For IP, burst-device rows are
  also removed so the result is not an echo of the device artifact.
- Fraud rates are the mean of `class` over the relevant rows.

## Device gaps

{render(dev)}

## IP gaps

{render(ip)}

## Why the IP table is almost empty

`ip_address` is uniform-random over the 32-bit space (`docs/ip_cpi_diagnostics.md`), so
repeated IPs are essentially absent: **{int((ip_count >= 2).sum()):,}** of
**{ip_count.size:,}** IPs appear more than once in the whole dataset. There is no IP
lookahead signal to measure.

For completeness, before burst removal the full dataset has
**{int((device_count >= 2).sum()):,}** of **{device_count.size:,}** devices with 2+ orders;
the clean cohort above is what remains after removing burst devices.

## Conclusion

{verdict}

## Decision

{"Task 2 (the lookahead-count experiment) is **not** run: the condition for stopping was met." if stop else "Task 2 (the lookahead-count experiment) proceeds."}
"""
    out = DOCS_DIR / "device_gap_diagnostic.md"
    out.write_text(report, encoding="utf-8")
    print("\n" + table.to_string(index=False))
    print(f"\nstop_condition_met={stop}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
