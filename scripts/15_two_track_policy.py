"""
Script: 15_two_track_policy.py
Purpose: measure the two-track policy ("known device -> model, new device ->
step-up") against the current model-only ranking on the chronological test set.

The policy is implemented in src/decision_policy.py. This script answers two
questions:

  1. At the same number of interventions, does the two-track policy cover more
     frauds than simply ranking every order with the model?
  2. If step-up is cheaper than a manual review, at what cost ratio does the
     policy break even? (Step-up effectiveness is unknown in this dataset, so
     the answer is reported for 25%, 50% and 100% catch rates.)

Nothing is overwritten; results are written to
data/processed/two_track_policy.csv (git-ignored).

Run from the project root:

    python scripts/15_two_track_policy.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import FEATURES_CSV, THRESHOLD_JSON
from src.decision_policy import assign_decisions, summarise_decisions
from src.scoring import score_orders

pd.set_option("display.width", 200)


def main() -> None:
    df = pd.read_csv(FEATURES_CSV)
    test = cast(pd.DataFrame, df.loc[df["split"] == "test"].copy())
    orders = cast(pd.DataFrame, test.drop(columns=["class", "split"]).rename(
        columns={"transaction_id": "order_ref"}
    ))
    scored = score_orders(orders)
    threshold = json.loads(THRESHOLD_JSON.read_text())["threshold"]

    frame = cast(pd.DataFrame, test.loc[:, ["class", "users_per_device", "purchase_value"]].reset_index(drop=True).copy())
    frame["risk_score"] = cast(pd.Series, scored["risk_score"]).to_numpy()
    y = frame["class"].to_numpy()
    n = len(frame)
    total_frauds = int(y.sum())
    known = frame["users_per_device"].ge(2).to_numpy()
    new = ~known

    print(f"threshold {threshold:.6f} | test rows {n:,} | frauds {total_frauds:,}")
    print(f"known device {int(known.sum()):,} (frauds {int(y[known].sum()):,}) | "
          f"new device {int(new.sum()):,} (frauds {int(y[new].sum()):,})")

    # ── 1. decision mix ───────────────────────────────────────────────────────
    print("\n== decision mix at the champion threshold ==")
    variants = {
        "all new devices": None,
        "new >= $49 (top 25% value)": float(frame.loc[new, "purchase_value"].quantile(0.75)),
        "new >= $62 (top 10% value)": float(frame.loc[new, "purchase_value"].quantile(0.90)),
    }
    for label, cutoff in variants.items():
        decisions = assign_decisions(
            frame["users_per_device"], frame["risk_score"], threshold,
            purchase_value=frame["purchase_value"], step_up_min_value=cutoff,
        )
        table = summarise_decisions(decisions, y)
        print(f"\n{label} (cutoff={cutoff}):")
        print((table.assign(
            share=lambda d: (100 * d["share"]).round(1),
            fraud_rate=lambda d: (100 * d["fraud_rate"]).round(2),
            share_of_frauds=lambda d: (100 * d["share_of_frauds"]).round(1),
        )).to_string())

    # ── 2. equal intervention volume ──────────────────────────────────────────
    by_score = np.argsort(-np.asarray(frame["risk_score"]), kind="stable")
    known_by_score = by_score[known[by_score]]
    new_by_value = np.argsort(-frame["purchase_value"].to_numpy(), kind="stable")
    new_by_value = new_by_value[new[new_by_value]]
    known_n = int(known.sum())

    def model_only(k: int) -> int:
        return int(y[by_score[:k]].sum())

    def two_track(k: int) -> int:
        if k <= known_n:
            idx = known_by_score[:k]
        else:
            idx = np.concatenate([known_by_score, new_by_value[: k - known_n]])
        return int(y[idx].sum())

    print("\n== frauds covered at equal intervention volume ==")
    rows = []
    for share in (0.01, 0.02, 0.05, 0.069, 0.10, 0.168, 0.301):
        k = int(np.ceil(n * share))
        rows.append({
            "interventions": k,
            "share": f"{share:.1%}",
            "model_only": model_only(k),
            "two_track": two_track(k),
            "delta": two_track(k) - model_only(k),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # ── 3. step-up sensitivity + break-even cost ──────────────────────────────
    base = model_only(1560)  # champion threshold queue
    cum = np.cumsum(y[by_score])

    def interventions_for(target: float) -> int:
        i = int(np.searchsorted(cum, target, side="left"))
        return min(i + 1, n)

    print(f"\n== step-up sensitivity (manual review fixed at {base} frauds / 1,560 orders) ==")
    sens = []
    for label, cutoff in variants.items():
        idx = new_by_value if cutoff is None else new_by_value[
            frame.loc[new_by_value, "purchase_value"].ge(cutoff).to_numpy()
        ]
        checks = len(idx)
        touched = int(y[idx].sum())
        for rate in (0.25, 0.50, 1.00):
            target = base + touched * rate
            n_model = interventions_for(target)
            breakeven = (n_model - 1560) / checks if checks else float("nan")
            sens.append({
                "step_up": label,
                "checks": checks,
                "frauds_touched": touched,
                "catch": f"{rate:.0%}",
                "total_frauds": round(target, 1),
                "coverage": f"{target / total_frauds:.1%}",
                "model_only_interventions": n_model,
                "break_even_cost_ratio": round(breakeven, 2),
            })
    print(pd.DataFrame(sens).to_string(index=False))

    out = FEATURES_CSV.parent / "two_track_policy.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved: {out}")

    print(
        "\nVerdict: at equal intervention count the two-track policy is equal to "
        "model-only up to ~6.9% of orders and slightly worse above it. It only "
        "pays off if step-up is effective AND cheaper than a manual review; see "
        "break_even_cost_ratio."
    )


if __name__ == "__main__":
    main()
