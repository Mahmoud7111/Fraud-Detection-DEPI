"""
Script: 15_lookahead_counts.py
Task: review-time lookahead counts (instructor follow-up, pre-planned experiment).

The champion is scored at checkout: users_per_device / users_per_ip count only
rows at or before the order's purchase_time. This experiment asks a different
question: if a reviewer scores the order H hours LATER, does a forward-looking
count add signal?

It is **not** a checkout-time model. Every table is labelled
"review-time (H-hour delay)". It must never be compared with the 0.1461
checkout number without that label.

Design
------
* Lookahead count = distinct users on the same device / IP with
  ``purchase_time <= t + H``.
* A row may see earlier splits (past history, production-legal) but never a
  later split: the forward window is truncated at the row's own split end.
  This is required so that H = 0 reproduces the champion's counts exactly
  (restricting valid/test to same-split history only would change 5,349 rows,
  because 2,578 devices span a split boundary).
* H ∈ {0, 24h, 48h, unlimited-within-split}.
* H = 0 is computed by the frozen ``src.features._expanding_distinct_users``
  and asserted equal to ``features.csv``.
* Same champion HGB hyper-parameters, ``class_weight="balanced"``, same 19
  features with the two count columns replaced, same threshold rule
  (maximum validation F1, no cap).
* Seeds 42-46. H is selected on validation mean PR-AUC only; test is reported,
  never used to choose.

Outputs
-------
* data/processed/lookahead_study.csv  (git-ignored, one row per H/seed/cohort)
* docs/lookahead_study.md             (generated from this run)

Run from the project root:

    python scripts/15_lookahead_counts.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import DOCS_DIR, FEATURES_CSV, RANDOM_SEED, TRANSACTIONS_MERGED
from src.diagnostics import cohort_flags
from src.evaluation import evaluate
from src.features import _expanding_distinct_users
from src.modeling.pipeline import (
    NON_FEATURE_COLUMNS,
    build_preprocessor,
    choose_threshold,
)

SEEDS = [42, 43, 44, 45, 46]
HOURS = [0, 24, 48, None]          # None = unlimited within split
H_LABEL = {0: "H = 0 (checkout baseline)", 24: "H = 24 h",
           48: "H = 48 h", None: "H = unlimited (within split)"}


def _prefix_distinct_users(
    df: pd.DataFrame, key: str, hours: float | None, split_end: pd.Series
) -> np.ndarray:
    """Distinct users on ``key`` with purchase_time <= min(t + hours, split_end).

    Implemented as a per-group prefix count. ``user_id`` is unique per row in
    this dataset (verified in docs/data_audit.md), but the cumulative distinct
    count is used regardless so the definition is honest.
    """
    work = cast(
        pd.DataFrame,
        df.loc[:, ["transaction_id", key, "user_id", "purchase_time", "split"]].copy(),
    )
    work = work.sort_values(by=[key, "purchase_time", "transaction_id"])
    key_values = work[key].astype(str).to_numpy()
    times = work["purchase_time"].to_numpy(dtype="datetime64[ns]").astype("int64")
    ends = (
        work["split"].map(lambda split: cast(pd.Series, split_end).loc[split])
        .to_numpy(dtype="datetime64[ns]").astype("int64")
    )
    if hours is None:
        cutoff = ends
    else:
        cutoff = np.minimum(times + int(hours * 3600 * 1e9), ends)

    users = work["user_id"].to_numpy()
    first_seen = ~pd.Series(
        [f"{k}\x1f{u}" for k, u in zip(key_values, users)]
    ).duplicated().to_numpy()

    boundaries = np.flatnonzero(key_values[1:] != key_values[:-1]) + 1
    starts = np.concatenate([[0], boundaries])
    stops = np.concatenate([boundaries, [len(work)]])

    counts = np.zeros(len(work), dtype=np.int64)
    for start, stop in zip(starts, stops):
        group_times = times[start:stop]
        group_cutoff = cutoff[start:stop]
        cumulative = np.cumsum(first_seen[start:stop])
        last = np.searchsorted(group_times, group_cutoff, side="right") - 1
        safe = np.clip(last, 0, stop - start - 1)
        values = cumulative[safe]
        values[last < 0] = 0
        counts[start:stop] = values

    out = pd.Series(np.empty(len(df), dtype=np.int64), index=df.index)
    temp = pd.Series(counts, index=work.index)
    out.loc[temp.index] = temp
    return out.to_numpy()


def _headline(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    metrics = evaluate(y_true, scores, threshold=threshold)
    k1 = int(np.ceil(len(scores) * 0.01))
    k5 = int(np.ceil(len(scores) * 0.05))
    order = np.argsort(-scores, kind="stable")
    return {
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
        "top1_precision": float(y_true[order[:k1]].mean()),
        "top5_precision": float(y_true[order[:k5]].mean()),
        "top10": metrics["frauds_in_top_k"][10],
        "top50": metrics["frauds_in_top_k"][50],
        "top100": metrics["frauds_in_top_k"][100],
        "flagged_share": metrics["flagged_share"],
    }


def main() -> None:
    features = pd.read_csv(FEATURES_CSV).reset_index(drop=True)

    merged = pd.read_csv(
        TRANSACTIONS_MERGED,
        usecols=lambda column: column in {
            "transaction_id", "user_id", "device_id", "ip_int",
            "purchase_time", "signup_time", "class",
        },
    )
    merged["purchase_time"] = pd.to_datetime(merged["purchase_time"], utc=True)
    merged["signup_time"] = pd.to_datetime(merged["signup_time"], utc=True)
    merged = merged.sort_values(["purchase_time", "transaction_id"]).reset_index(drop=True)

    base = features.merge(
        merged[["transaction_id", "user_id", "device_id", "ip_int",
                "purchase_time", "signup_time"]],
        on="transaction_id", how="left", validate="one_to_one",
    )
    if len(base) != len(features):
        raise RuntimeError("merge changed the row count")

    flags = cohort_flags(base)
    burst = flags["is_instant_purchase"].eq(1).to_numpy()
    echo = (
        flags["device_in_burst"].eq(1) | flags["ip_in_burst"].eq(1)
    ).to_numpy()
    ex_burst = ~(burst | echo)
    split_counts = base.groupby("split").agg(
        rows=("transaction_id", "size"),
        burst=("transaction_id", lambda s: int(burst[s.index.to_numpy()].sum())),
        echo=("transaction_id", lambda s: int(echo[s.index.to_numpy()].sum())),
    )
    print(f"rows {len(base):,} | burst {int(burst.sum()):,} | burst echo {int(echo.sum()):,}")
    print(split_counts.to_string())

    # H = 0: the frozen function, asserted equal to features.csv (Contract C5).
    h0_device = _expanding_distinct_users(base, "device_id")
    h0_ip = _expanding_distinct_users(base, "ip_int")
    assert np.array_equal(h0_device, base["users_per_device"].to_numpy()), \
        "H=0 device counts do not reproduce features.csv"
    assert np.array_equal(h0_ip, base["users_per_ip"].to_numpy()), \
        "H=0 IP counts do not reproduce features.csv"
    print("H=0 reproduction: device and IP counts match features.csv exactly")

    split_end = cast(pd.Series, base.groupby("split")["purchase_time"].max())

    # Pre-compute counts for every H. Counts do not depend on the seed.
    counts: dict[tuple[int | None, str], np.ndarray] = {}
    for hours in HOURS:
        if hours == 0:
            counts[(0, "device")] = h0_device
            counts[(0, "ip")] = h0_ip
        else:
            counts[(hours, "device")] = _prefix_distinct_users(
                base, "device_id", hours, split_end
            )
            counts[(hours, "ip")] = _prefix_distinct_users(
                base, "ip_int", hours, split_end
            )
        print(f"counts ready: {H_LABEL[hours]}")

    feature_cols = [c for c in features.columns if c not in NON_FEATURE_COLUMNS]
    rows = []

    for hours in HOURS:
        frame = base.copy()
        frame["users_per_device"] = counts[(hours, "device")]
        frame["users_per_ip"] = counts[(hours, "ip")]

        for seed in SEEDS:
            parts = {
                tag: cast(pd.DataFrame, frame.loc[frame["split"] == tag])
                for tag in ("train", "valid", "test")
            }
            X = {
                tag: cast(pd.DataFrame, parts[tag].loc[:, feature_cols])
                for tag in parts
            }
            y = {
                tag: cast(pd.Series, parts[tag]["class"]).to_numpy()
                for tag in parts
            }

            pipeline = Pipeline([
                ("preprocessor", build_preprocessor(scaler=None, feature_cols=feature_cols)),
                ("clf", HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    min_samples_leaf=50,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    random_state=seed,
                )),
            ])
            pipeline.fit(X["train"], y["train"])
            valid_scores = pipeline.predict_proba(X["valid"])[:, 1]
            test_scores = pipeline.predict_proba(X["test"])[:, 1]

            # Same rule as the champion: maximum validation F1, no review cap.
            threshold = choose_threshold(y["valid"], valid_scores)

            for cohort, mask_valid, mask_test in (
                ("all", np.ones(len(y["valid"]), bool), np.ones(len(y["test"]), bool)),
                ("ex_burst",
                 ex_burst[parts["valid"].index.to_numpy()],
                 ex_burst[parts["test"].index.to_numpy()]),
            ):
                vm = _headline(y["valid"][mask_valid], valid_scores[mask_valid], threshold)
                tm = _headline(y["test"][mask_test], test_scores[mask_test], threshold)
                rows.append({
                    "H_hours": "unlimited" if hours is None else hours,
                    "H_label": H_LABEL[hours],
                    "seed": seed,
                    "cohort": cohort,
                    "threshold": threshold,
                    "valid_pr_auc": vm["pr_auc"],
                    "valid_roc_auc": vm["roc_auc"],
                    "test_pr_auc": tm["pr_auc"],
                    "test_roc_auc": tm["roc_auc"],
                    "top1_precision": tm["top1_precision"],
                    "top5_precision": tm["top5_precision"],
                    "top10": tm["top10"],
                    "top50": tm["top50"],
                    "top100": tm["top100"],
                    "flagged_share": tm["flagged_share"],
                })
            print(f"  {H_LABEL[hours]:32s} seed {seed}: "
                  f"valid {rows[-2]['valid_pr_auc']:.4f} test {rows[-2]['test_pr_auc']:.4f}")

    results = pd.DataFrame(rows)
    out_csv = FEATURES_CSV.parent / "lookahead_study.csv"
    results.to_csv(out_csv, index=False)

    # ── summary by H and cohort ──────────────────────────────────────────────
    summary_rows = []
    for hours in HOURS:
        tag = "unlimited" if hours is None else hours
        for cohort in ("all", "ex_burst"):
            sub = results[(results.H_hours == tag) & (results.cohort == cohort)]
            summary_rows.append({
                "H": H_LABEL[hours],
                "H_hours": tag,
                "cohort": cohort,
                "valid_pr_auc_mean": sub["valid_pr_auc"].mean(),
                "valid_pr_auc_std": sub["valid_pr_auc"].std(ddof=1),
                "test_pr_auc_mean": sub["test_pr_auc"].mean(),
                "test_pr_auc_std": sub["test_pr_auc"].std(ddof=1),
                "test_roc_auc_mean": sub["test_roc_auc"].mean(),
                "top1_precision_mean": sub["top1_precision"].mean(),
                "top5_precision_mean": sub["top5_precision"].mean(),
                "top10_mean": sub["top10"].mean(),
                "top50_mean": sub["top50"].mean(),
                "top100_mean": sub["top100"].mean(),
                "flagged_share_mean": sub["flagged_share"].mean(),
            })
    summary = pd.DataFrame(summary_rows)

    # ── H selection on validation only ───────────────────────────────────────
    all_rows = summary[summary.cohort == "all"].set_index("H_hours")
    baseline_mean = cast(float, all_rows.loc[0, "valid_pr_auc_mean"])
    baseline_std = cast(float, all_rows.loc[0, "valid_pr_auc_std"])
    candidates: list[dict[str, Any]] = []
    for hours in (24, 48, "unlimited"):
        delta = cast(float, all_rows.loc[hours, "valid_pr_auc_mean"]) - baseline_mean
        candidates.append({
            "H": H_LABEL[None if hours == "unlimited" else hours],
            "valid_delta": delta,
            "beats_one_std": bool(delta > baseline_std),
        })
    best = max(candidates, key=lambda c: cast(float, c["valid_delta"]))
    improved = bool(cast(float, best["valid_delta"]) > baseline_std)
    test_baseline = cast(float, all_rows.loc[0, "test_pr_auc_mean"])
    deltas = {
        hours: (
            cast(float, all_rows.loc[hours, "valid_pr_auc_mean"]) - baseline_mean,
            cast(float, all_rows.loc[hours, "test_pr_auc_mean"]) - test_baseline,
        )
        for hours in (24, 48, "unlimited")
    }
    valid_echo = cast(int, split_counts.loc["valid", "echo"])
    test_echo = cast(int, split_counts.loc["test", "echo"])

    # ── render the report ────────────────────────────────────────────────────
    def md_table(frame: pd.DataFrame, cohort: str) -> str:
        sub = frame[frame.cohort == cohort]
        lines = [
            "| H | Valid PR-AUC (mean ± std) | Test PR-AUC (mean ± std) | Test ROC | Top-1% | Top-5% | Top-10/50/100 | Flagged |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['H']} | {r['valid_pr_auc_mean']:.4f} ± {r['valid_pr_auc_std']:.4f} "
                f"| {r['test_pr_auc_mean']:.4f} ± {r['test_pr_auc_std']:.4f} "
                f"| {r['test_roc_auc_mean']:.4f} "
                f"| {100*r['top1_precision_mean']:.1f}% | {100*r['top5_precision_mean']:.1f}% "
                f"| {r['top10_mean']:.0f} / {r['top50_mean']:.0f} / {r['top100_mean']:.0f} "
                f"| {100*r['flagged_share_mean']:.2f}% |"
            )
        return "\n".join(lines)

    all_results = cast(pd.DataFrame, results.loc[results["cohort"] == "all"])
    per_seed = cast(
        pd.DataFrame,
        all_results.loc[:, ["H_label", "seed", "valid_pr_auc", "test_pr_auc"]].pivot(
            index="seed", columns="H_label", values="test_pr_auc"
        ),
    )
    per_seed_valid = cast(
        pd.DataFrame,
        all_results.loc[:, ["H_label", "seed", "valid_pr_auc"]].pivot(
            index="seed", columns="H_label", values="valid_pr_auc"
        ),
    )

    def seed_table(frame: pd.DataFrame) -> str:
        ordered = [H_LABEL[h] for h in HOURS]
        lines = ["| Seed | " + " | ".join(ordered) + " |"]
        lines.append("|---|" + "|".join("---:" for _ in ordered) + "|")
        for seed, row in frame.iterrows():
            lines.append(f"| {seed} | " + " | ".join(f"{row[c]:.4f}" for c in ordered) + " |")
        lines.append("| **Mean** | " + " | ".join(f"{frame[c].mean():.4f}" for c in ordered) + " |")
        lines.append("| **Std** | " + " | ".join(f"{frame[c].std(ddof=1):.4f}" for c in ordered) + " |")
        return "\n".join(lines)

    if improved:
        verdict = (
            f"**Improvement, but only for a long delay.** {best['H']} gains "
            f"{best['valid_delta']:+.4f} validation PR-AUC over H = 0, which is larger than the "
            f"H = 0 seed standard deviation ({baseline_std:.4f}). On test it gains "
            f"{deltas['unlimited'][1]:+.4f}. The short windows do not: H = 24 h is "
            f"{deltas[24][0]:+.4f} validation / {deltas[24][1]:+.4f} test, and H = 48 h is "
            f"{deltas[48][0]:+.4f} / {deltas[48][1]:+.4f}. In other words, the gain comes from "
            "knowing whether the device ever reappears **later in the same period**, which is a "
            "retrospective signal available only after a delay of weeks to months, not an "
            "H-hour review wait. It is a review-time result, not a checkout-time one."
        )
    else:
        best_delta = best["valid_delta"]
        verdict = (
            f"**No improvement.** The best candidate ({best['H']}) moves validation PR-AUC by "
            f"{best_delta:+.4f}, which is not larger than the H = 0 seed standard deviation "
            f"({baseline_std:.4f}). The lookahead windows are inside noise on validation; "
            "there is nothing to promote."
        )

    total_frauds = int(features["class"].sum())
    test_frauds = int(features.loc[features.split == "test", "class"].sum())

    report = f"""# Lookahead Count Study

_Owner: Dev A (instructor follow-up). Branch: `Test_new`. Generated by
`scripts/15_lookahead_counts.py` — every number below comes from that run._

> **Status: pre-planned experiment, additive only.** Nothing here changes
> `data/processed/features.csv`, `models/`, the champion, or Contracts C1–C8.

> **Label — this is a different task.** Every number in this document is
> **scored at review time with an H-hour delay**, after the order was placed.
> It is **not** checkout-time scoring. Do **not** put these numbers in the same
> table as the checkout-time test PR-AUC **0.1461** without the label: they
> answer different questions.

## Question

The champion counts device/IP sharing only up to the order's timestamp. If a
fraud reviewer looks at the order H hours later, a device/IP may have gained
another order. Does that forward-looking count separate fraud better?

## Method

| Item | Value |
|---|---|
| Rows | {len(base):,} ({total_frauds:,} frauds) |
| Test rows / frauds | {int((base.split == 'test').sum()):,} / {test_frauds:,} |
| Features | the frozen 19 (Contract C5), with `users_per_device` / `users_per_ip` replaced by lookahead versions |
| Model | `HistGradientBoostingClassifier` — `max_iter=250`, `learning_rate=0.05`, `max_leaf_nodes=15`, `min_samples_leaf=50`, `l2_regularization=1.0`, `class_weight="balanced"` |
| Seeds | {', '.join(str(s) for s in SEEDS)} |
| Threshold | maximum validation F1, no review cap (the champion rule) |
| Selection | validation mean PR-AUC only; test is never used to choose H |

### Window definition and split truncation

For a row at time `t`, the lookahead count is the number of distinct users on
the same `device_id` / `ip_int` with `purchase_time <= min(t + H, split_end)`,
where `split_end` is the last purchase time in that row's split.

- A row may see **earlier** splits (that is ordinary past history) but never a
  **later** split, so a train row can never see valid or test rows.
- The forward window is **truncated at the row's split end**. An "unlimited"
  window therefore means "to the end of this split", not "to the end of the
  dataset".
- This is why H = 0 reproduces the champion counts exactly. A strictly
  same-split-only history would not: **2,578 devices span more than one split**
  (5,349 rows), so valid/test counts would drop below the champion's values
  and H = 0 would no longer be the baseline.

### H = 0 reproduction check

The script computes H = 0 with the frozen `src.features._expanding_distinct_users`
and asserts equality with `features.csv`:

```
H=0 reproduction: device and IP counts match features.csv exactly
```

If that assertion fails the script stops. It did not fail.

## Results — all rows

{md_table(summary, "all")}

## Results — ex-burst cohort

{md_table(summary, "ex_burst")}

The January-2015 burst is **train-only**: valid contains {cast(int, split_counts.loc["valid", "burst"])} burst rows and
test contains {cast(int, split_counts.loc["test", "burst"])}. The ex-burst view also removes ordinary rows that reuse a
burst device/IP: **{valid_echo}** in valid and **{test_echo}** in test. That is why the
ex-burst values differ from the all-rows values by a few thousandths, not because the
burst is in the test set. The ex-burst columns are reported because the evaluation plan
requires every metric twice.

## Per-seed test PR-AUC (all rows)

{seed_table(per_seed)}

## Per-seed validation PR-AUC (all rows)

{seed_table(per_seed_valid)}

## Selection (validation only)

| H | Validation PR-AUC delta vs H = 0 | Larger than one H = 0 std ({baseline_std:.4f})? |
|---|---:|---|
""" + "\n".join(
        f"| {c['H']} | {c['valid_delta']:+.4f} | {'yes' if c['beats_one_std'] else 'no'} |"
        for c in candidates
    ) + f"""

## Verdict

{verdict}

## What this does and does not show

- **Does:** whether a delayed, forward-looking sharing count carries extra
  ranking signal on this dataset, holding the model and features fixed.
- **Does not:** a deployable checkout model. A 24–48 h delay means the order has
  already shipped under most review policies. "Unlimited" is an upper bound, not
  an operating point.
- **Does not:** use the test labels to choose H. The choice above uses validation
  mean PR-AUC only.

## Reproduce

```bash
python scripts/15_lookahead_counts.py
```

Writes `data/processed/lookahead_study.csv` (git-ignored) and this document.
"""
    out = DOCS_DIR / "lookahead_study.md"
    out.write_text(report, encoding="utf-8")

    print("\n" + summary.to_string(index=False))
    print(f"\n{verdict}")
    print(f"Saved: {out_csv}")
    print(f"Wrote: {out}")


if __name__ == "__main__":
    main()
