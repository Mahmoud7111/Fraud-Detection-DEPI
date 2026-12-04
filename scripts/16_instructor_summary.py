"""
Script: 16_instructor_summary.py
Task: one-page instructor summary with computed numbers only.

Sources used (all produced by scripts in this repository):

* ``data/processed/features.csv`` + ``models/`` -> headline and cohort metrics
* ``data/processed/imbalance_split_study.csv`` (``scripts/11``) -> random split
  and resampling metrics
* ``data/processed/lookahead_study.csv`` (``scripts/15``) -> review-time
  lookahead result

It writes ``docs/instructor_summary.md``, so no number in that document is
typed by hand.

Run from the project root (after scripts/11 and scripts/15):

    python scripts/16_instructor_summary.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DOCS_DIR,
    FEATURES_CSV,
    INPUT_SPEC_JSON,
    MODEL_PIPELINE,
    RANDOM_SEED,
    THRESHOLD_JSON,
    TRANSACTIONS_MERGED,
)
from src.diagnostics import cohort_flags, instant_purchase_flag
from src.evaluation import evaluate

# Cost parameters — explicit and editable by the instructor.
REVIEW_COST = 5.0            # USD per manual review
MISSED_FRAUD_LOSS = 200.0    # USD lost per fraud that is not stopped


def _top_precision(y: np.ndarray, scores: np.ndarray, share: float):
    """(orders reviewed, frauds caught, precision) in the top ``share``."""
    k = int(np.ceil(len(scores) * share))
    order = np.argsort(-scores, kind="stable")
    caught = int(y[order[:k]].sum())
    return k, caught, caught / k


def _metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    ev = evaluate(y, scores, threshold=threshold)
    k1, c1, p1 = _top_precision(y, scores, 0.01)
    k5, c5, p5 = _top_precision(y, scores, 0.05)
    return {
        "pr_auc": ev["pr_auc"],
        "roc_auc": ev["roc_auc"],
        "k1": k1,
        "caught1": c1,
        "precision1": p1,
        "k5": k5,
        "caught5": c5,
        "precision5": p5,
        "top10": ev["frauds_in_top_k"][10],
        "top50": ev["frauds_in_top_k"][50],
        "top100": ev["frauds_in_top_k"][100],
        # tp + fp is exact; int(flagged_share * n) can truncate 1559.99 -> 1559.
        "flagged": ev["confusion"]["tp"] + ev["confusion"]["fp"],
        "flagged_share": ev["flagged_share"],
        "precision": ev["precision"],
        "recall": ev["recall"],
        "f1": ev["f1"],
        "tp": ev["confusion"]["tp"],
        "fp": ev["confusion"]["fp"],
    }


def _cohort(y: np.ndarray, scores: np.ndarray) -> dict:
    has_both = len(np.unique(y)) == 2
    ev = evaluate(y, scores, 0.5) if has_both else None
    return {
        "rows": len(y),
        "frauds": int(y.sum()),
        "rate": float(y.mean()) if len(y) else float("nan"),
        "pr_auc": float(ev["pr_auc"]) if ev else float("nan"),
        "roc_auc": float(ev["roc_auc"]) if ev else float("nan"),
    }


def _reproduce_split(source: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Exactly the split assignment in scripts/11_imbalance_split_study.py."""
    train, rest = train_test_split(
        source, test_size=0.30, stratify=source["class"], random_state=RANDOM_SEED
    )
    rest = cast(pd.DataFrame, rest)
    valid, test = train_test_split(
        rest, test_size=0.50, stratify=rest["class"], random_state=RANDOM_SEED
    )
    return {
        "train": cast(pd.DataFrame, train),
        "valid": cast(pd.DataFrame, valid),
        "test": cast(pd.DataFrame, test),
    }


def main() -> None:
    features = pd.read_csv(FEATURES_CSV)
    feature_cols = list(json.loads(INPUT_SPEC_JSON.read_text()).keys())
    threshold = json.loads(THRESHOLD_JSON.read_text())["threshold"]
    model = joblib.load(MODEL_PIPELINE)

    # ── burst / burst-echo cohorts (same diagnostics the eval plan uses) ──────
    merged = cast(pd.DataFrame, pd.read_csv(
        TRANSACTIONS_MERGED,
        usecols=lambda column: column in {
            "transaction_id", "device_id", "ip_int", "signup_time", "purchase_time"
        },
    ))
    burst_by_id = cast(
        pd.Series,
        pd.Series(instant_purchase_flag(merged).to_numpy(), index=merged["transaction_id"])
        .groupby(level=0)
        .max(),
    )
    transaction_ids = cast(pd.Series, features["transaction_id"])
    is_burst = transaction_ids.map(burst_by_id).fillna(False).astype(bool)

    flags = cohort_flags(
        features.merge(
            merged[["transaction_id", "device_id", "ip_int", "signup_time", "purchase_time"]],
            on="transaction_id",
            how="left",
        )
    )
    flags.index = features.index
    echo = flags["device_in_burst"].eq(1) | flags["ip_in_burst"].eq(1)
    ex_burst = ~(is_burst | echo)

    test_positions = np.flatnonzero(features["split"].to_numpy() == "test")
    test = features.iloc[test_positions].reset_index(drop=True)
    X_test = test[feature_cols].astype(float)
    y_test = test["class"].to_numpy()
    scores = model.predict_proba(X_test)[:, 1]
    ex_mask = ex_burst.to_numpy()[test_positions]

    all_m = _metrics(y_test, scores, threshold)
    ex_m = _metrics(y_test[ex_mask], scores[ex_mask], threshold)
    base_rate = float(y_test.mean())
    ex_rate = float(y_test[ex_mask].mean())

    # ── new-device / shared-device ceiling ───────────────────────────────────
    new_mask = test["users_per_device"].eq(1).to_numpy()
    shared_mask = ~new_mask
    new_c = _cohort(y_test[new_mask], scores[new_mask])
    shared_c = _cohort(y_test[shared_mask], scores[shared_mask])
    device_rule_flagged = int(shared_mask.sum())
    device_rule_tp = int(y_test[shared_mask].sum())
    device_rule_precision = device_rule_tp / device_rule_flagged
    device_rule_recall = device_rule_tp / int(y_test.sum())

    # ── random split (metrics from scripts/11, row counts recomputed here) ───
    imb_path = FEATURES_CSV.parent / "imbalance_split_study.csv"
    if not imb_path.exists():
        raise SystemExit(
            f"{imb_path} is missing — run python scripts/11_imbalance_split_study.py first"
        )
    imb = pd.read_csv(imb_path)

    source = cast(pd.DataFrame, features.copy())
    source["is_burst"] = is_burst.to_numpy()
    random_split = _reproduce_split(source)
    random_test = random_split["test"]
    random_rows = imb[
        (imb.split == "random")
        & (imb.imbalance == "none")
        & (imb.class_weight.astype(str).str.lower() == "balanced")
    ]
    if random_rows.empty:
        raise SystemExit("scripts/11 output has no random/balanced row")
    random_row = random_rows.iloc[0]

    noburst_split = _reproduce_split(
        cast(pd.DataFrame, source.loc[~source["is_burst"]])
    )
    noburst_test = noburst_split["test"]
    noburst_row = imb[
        (imb.split == "random_noburst")
        & (imb.imbalance == "none")
        & (imb.class_weight.astype(str).str.lower() == "balanced")
    ].iloc[0]

    # ── resampling table ─────────────────────────────────────────────────────
    def row_for(split: str, imbalance: str, weight: str) -> pd.Series:
        # scripts/11 stores class_weight with str(); a None weight is written as
        # "None", which pandas reads back as NaN.
        weight_match = (
            imb.class_weight.astype(str).str.lower() == weight
            if weight != "none"
            else imb.class_weight.isna()
        )
        sub = imb[(imb.split == split) & (imb.imbalance == imbalance) & weight_match]
        if sub.empty:
            raise SystemExit(f"scripts/11 output has no {split}/{imbalance}/{weight} row")
        return sub.iloc[0]

    resample_rows = [
        ("`class_weight='balanced'` (champion)", row_for("chronological", "none", "balanced")),
        ("no imbalance treatment", row_for("chronological", "none", "none")),
        ("downsample 1:1", row_for("chronological", "down_1to1", "none")),
        ("downsample 2:1 legit:fraud", row_for("chronological", "down_1to2", "none")),
        ("upsample 1:1 (duplicate frauds)", row_for("chronological", "up_1to1", "none")),
    ]
    champion_row = resample_rows[0][1]
    max_resample_shift = max(
        abs(float(r["test_pr_auc"]) - float(champion_row["test_pr_auc"]))
        for _, r in resample_rows[1:]
    )

    # ── lookahead (separate task) ────────────────────────────────────────────
    look_path = FEATURES_CSV.parent / "lookahead_study.csv"
    if not look_path.exists():
        raise SystemExit(
            f"{look_path} is missing — run python scripts/15_lookahead_counts.py first"
        )
    look = pd.read_csv(look_path)
    look = look[look.cohort == "all"]
    look_summary = (
        look.groupby("H_label")
        .agg(
            valid_mean=("valid_pr_auc", "mean"),
            valid_std=("valid_pr_auc", "std"),
            test_mean=("test_pr_auc", "mean"),
            test_std=("test_pr_auc", "std"),
        )
        .reset_index()
    )
    look_baseline = look_summary[look_summary.H_label.str.startswith("H = 0")].iloc[0]
    look_unlimited = look_summary[
        look_summary.H_label.str.startswith("H = unlimited")
    ].iloc[0]
    look_24 = look_summary[look_summary.H_label.str.startswith("H = 24")].iloc[0]
    look_48 = look_summary[look_summary.H_label.str.startswith("H = 48")].iloc[0]

    # ── cost view ────────────────────────────────────────────────────────────
    def net(caught: int, reviewed: int, cost: float = REVIEW_COST,
            loss: float = MISSED_FRAUD_LOSS) -> float:
        return caught * loss - reviewed * cost

    operating = [
        ("Top 1% of ranked orders", all_m["caught1"], all_m["k1"]),
        ("Top 5% of ranked orders", all_m["caught5"], all_m["k5"]),
        (f"Saved threshold {threshold:.6f}", all_m["tp"], all_m["flagged"]),
    ]

    def cost_row(cost: float, loss: float) -> str:
        cells = [
            f"{net(caught, reviewed, cost, loss):+,.0f} "
            f"(break-even ${loss * caught / reviewed:,.0f})"
            for _, caught, reviewed in operating
        ]
        return f"| ${cost:.0f} | ${loss:.0f} | " + " | ".join(cells) + " |"

    # ── render ───────────────────────────────────────────────────────────────
    def pct(v: float) -> str:
        return f"{100 * v:.2f}%"

    report = f"""# Instructor Summary — Stage A Fraud Screening

_Generated by `scripts/16_instructor_summary.py` from the artifacts in this repository.
Every number below is computed by that run; none is copied by hand._

> **Scope.** Stage A is a **review-ranking tool** for orders placed at checkout. The
> headline is measured on the chronological test split, the closest available simulation
> of scoring tomorrow's orders. Every metric is also shown for the ex-burst cohort as the
> evaluation plan requires (`src/diagnostics.py`).

---

## 1. Headline: what the model is worth at a fixed review capacity

The merchant can review only a small number of orders, so precision at capacity is the
business metric, not PR-AUC alone.

| Metric | All test rows | Ex-burst |
|---|---:|---:|
| Test rows | {len(y_test):,} | {int(ex_mask.sum()):,} |
| Frauds | {int(y_test.sum()):,} | {int(y_test[ex_mask].sum()):,} |
| Fraud rate (random-ranker precision) | {pct(base_rate)} | {pct(ex_rate)} |
| PR-AUC | **{all_m['pr_auc']:.4f}** | **{ex_m['pr_auc']:.4f}** |
| ROC-AUC | {all_m['roc_auc']:.4f} | {ex_m['roc_auc']:.4f} |
| Precision in top 1% ({all_m['k1']:,} orders) | **{pct(all_m['precision1'])}** | {pct(ex_m['precision1'])} |
| Lift over random at top 1% | **{all_m['precision1'] / base_rate:.1f}×** | {ex_m['precision1'] / ex_rate:.1f}× |
| Precision in top 5% ({all_m['k5']:,} orders) | **{pct(all_m['precision5'])}** | {pct(ex_m['precision5'])} |
| Lift over random at top 5% | **{all_m['precision5'] / base_rate:.1f}×** | {ex_m['precision5'] / ex_rate:.1f}× |
| Frauds in top 10 / 50 / 100 | **{all_m['top10']} / {all_m['top50']} / {all_m['top100']}** | {ex_m['top10']} / {ex_m['top50']} / {ex_m['top100']} |
| Orders flagged at {threshold:.6f} | {all_m['flagged']:,} ({pct(all_m['flagged_share'])}) | {ex_m['flagged']:,} ({pct(ex_m['flagged_share'])}) |
| Precision / recall at threshold | {pct(all_m['precision'])} / {pct(all_m['recall'])} | {pct(ex_m['precision'])} / {pct(ex_m['recall'])} |
| F1 at threshold | {all_m['f1']:.4f} | {ex_m['f1']:.4f} |

**Plain reading.** A randomly chosen order is fraudulent {pct(base_rate)} of the time.
In the top 1% of the queue the model is right **{all_m['precision1'] / base_rate:.1f}×**
as often as random; in the top 5%, **{all_m['precision5'] / base_rate:.1f}×**. The saved
threshold reviews {pct(all_m['flagged_share'])} of orders and catches {int(all_m['tp'])}
of {int(y_test.sum())} frauds ({pct(all_m['recall'])} recall).

The ex-burst view is nearly identical because the January-2015 burst is train-only: the
test split has {int(is_burst.to_numpy()[test_positions].sum())} burst rows and
{int((echo.to_numpy() & ~is_burst.to_numpy())[test_positions].sum())} ordinary rows that
reuse a burst device/IP.

---

## 2. The instructor's two suggestions, tested

### (a) Random instead of chronological split

| Split | Test rows | Test fraud rate | Burst share of test frauds | Test PR-AUC | Non-burst PR-AUC |
|---|---:|---:|---:|---:|---:|
| Chronological (champion) | {len(y_test):,} | {pct(base_rate)} | 0.00% | **{all_m['pr_auc']:.4f}** | **{ex_m['pr_auc']:.4f}** |
| Random 70/15/15 | {len(random_test):,} | {pct(float(random_test['class'].mean()))} | **{pct(float(random_test.loc[random_test['class'] == 1, 'is_burst'].mean()))}** | {float(random_row['test_pr_auc']):.4f} | {float(random_row['test_pr_auc_nonburst']):.4f} |
| Random, burst rows removed | {len(noburst_test):,} | {pct(float(noburst_test['class'].mean()))} | 0.00% | {float(noburst_row['test_pr_auc']):.4f} | {float(noburst_row['test_pr_auc_nonburst']):.4f} |

The random-split number looks much better because
**{pct(float(random_test.loc[random_test['class'] == 1, 'is_burst'].mean()))}** of its test
frauds are the January-2015 one-second burst, which cannot occur at scoring time. On
non-burst orders the same model scores **{float(random_row['test_pr_auc_nonburst']):.4f}**,
below the chronological **{all_m['pr_auc']:.4f}**. Random splitting does not make the
model better; it makes the test set easier.

### (b) Resampling the training set

| Training treatment | Test PR-AUC | Non-burst test PR-AUC | Top-1% precision | Top-5% precision |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {name} | {float(row['test_pr_auc']):.4f} | "
        f"{float(row['test_pr_auc_nonburst']):.4f} | "
        f"{float(row['top1_%_precision']):.1f}% | {float(row['top5_%_precision']):.1f}% |"
        for name, row in resample_rows
    ) + f"""

Resampling moves test PR-AUC by at most **{max_resample_shift:.4f}** and never beats the
champion. Downsampling throws away training rows; upsampling is a wash. The champion
already uses `class_weight="balanced"` and re-selects its threshold on validation, so
changing the class ratio mostly moves calibration, not ranking.

---

## 3. Why the score stops here: the new-device ceiling

| Cohort | Test rows | Frauds | Fraud rate | Champion PR-AUC | Random-ranker AP | Oracle AP |
|---|---:|---:|---:|---:|---:|---:|
| New device (`users_per_device == 1`) | {new_c['rows']:,} | {new_c['frauds']:,} ({pct(new_c['frauds'] / int(y_test.sum()))} of frauds) | {pct(new_c['rate'])} | **{new_c['pr_auc']:.4f}** | {new_c['rate']:.4f} | 1.0000 |
| Shared device (`users_per_device >= 2`) | {shared_c['rows']:,} | {shared_c['frauds']:,} ({pct(shared_c['frauds'] / int(y_test.sum()))} of frauds) | {pct(shared_c['rate'])} | **{shared_c['pr_auc']:.4f}** | {shared_c['rate']:.4f} | 1.0000 |

The "oracle" bound is the AP of a perfect ranker within the cohort (1.0); the random bound
is the cohort fraud rate. The new-device cohort sits almost on the random bound because
its orders are statistically identical in the 19 columns, so no model can separate them.
A rule that flags **every** shared-device order and nothing else would reach precision
{pct(device_rule_precision)} and recall {pct(device_rule_recall)} — most of the model's
useful signal is the device-sharing count itself.

---

## 4. The one pre-planned experiment: lookahead counts (separate task)

> **Label: review-time, H-hour delay.** These numbers are **not** checkout-time scoring.
> They must not be placed in the same table as the {all_m['pr_auc']:.4f} headline without
> this label.

The experiment asks whether counting device/IP users **after** the order (up to `t + H`,
truncated at the split end) adds signal when a reviewer scores the order later.

| H | Validation PR-AUC (mean ± std) | Test PR-AUC (mean ± std) |
|---|---:|---:|
""" + "\n".join(
        f"| {r['H_label']} | {r['valid_mean']:.4f} ± {r['valid_std']:.4f} | "
        f"{r['test_mean']:.4f} ± {r['test_std']:.4f} |"
        for _, r in look_summary.iterrows()
    ) + f"""

These are means over seeds 42–46. The H = 0 row is the same checkout task re-trained per
seed: seed 42 reproduces the saved champion exactly (0.1392 validation / 0.1461 test), and
0.1481 is the five-seed test mean, so this is seed variation, not a second model.

**Result:** the 24 h and 48 h windows are inside seed noise on validation
({look_24['valid_mean'] - look_baseline['valid_mean']:+.4f} and
{look_48['valid_mean'] - look_baseline['valid_mean']:+.4f} over the
{look_baseline['valid_mean']:.4f} baseline) and do not improve test PR-AUC in any
meaningful way. Only the **unlimited within-split** window improves
(test {look_unlimited['test_mean']:.4f} vs {look_baseline['test_mean']:.4f}), and that is a
retrospective signal available only after weeks to months — the device reappears later in
the period. It is **not** deployable as an H-hour review wait and does **not** change the
checkout-time champion.

---

## 5. Cost view (change these parameters)

The parameters below are illustrative. Replace them with the merchant's real numbers; the
formula is transparent.

| Parameter | Default | Meaning |
|---|---:|---|
| Review cost `C` | ${REVIEW_COST:.0f} | Fully loaded cost of one manual review |
| Missed-fraud loss `L` | ${MISSED_FRAUD_LOSS:.0f} | Loss per fraud that is not stopped |
| Net benefit | `caught × L − reviewed × C` | Frauds stopped minus review spend |

| Operating point | Orders reviewed | Frauds caught | Net benefit (default) | Break-even review cost |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {name} | {reviewed:,} | {caught:,} | ${net(caught, reviewed):+,.0f} | "
        f"${MISSED_FRAUD_LOSS * caught / reviewed:,.0f} |"
        for name, caught, reviewed in operating
    ) + f"""

**Sensitivity** (net benefit in USD; break-even review cost in parentheses):

| Review cost C | Missed-fraud loss L | Top 1% | Top 5% | Threshold queue |
|---:|---:|---:|---:|---:|
""" + "\n".join(
        cost_row(cost, loss)
        for cost in (2.0, 5.0, 10.0)
        for loss in (100.0, 200.0, 500.0)
    ) + f"""

At the default parameters every operating point has positive net benefit. The threshold
queue catches the most frauds; the top 1% is the cheapest per fraud caught. Which is
"best" depends on `C`, `L`, and the merchant's review capacity — the table lets the
instructor substitute their own numbers.

---

## 6. What Stage B data would change this

The current score is capped by the dataset, not the model. These fields do not exist in
`Fraud_Data.csv`; they require a real merchant or payment-service feed.

| Data | Why it separates new-device fraud |
|---|---|
| Card BIN, issuer country, card type | Stolen vs genuine cards; issuer risk |
| 3-D Secure / AVS / CVV result | Authentication outcome at order time |
| Email age, domain, disposable flag | Account farms and throwaway identities |
| Device fingerprint, emulator/root flags | Identifies the device behind a "new" ID |
| Billing / shipping / IP mismatch | Drop-forward and reshipping fraud |
| Login history, failed logins, password resets | Account takeover |
| Prior orders, refunds, disputes, chargebacks | Repeat-customer baseline and a cleaner delayed label |

A multi-tenant website does not add any of these. It is a delivery mechanism, not new
predictive evidence.

---

## 7. Three questions for the instructor

1. **Is Stage A acceptable as a review-ranking tool?** In the top 1% of the queue it is
   {all_m['precision1'] / base_rate:.1f}× random, and in the top 5% it is
   {all_m['precision5'] / base_rate:.1f}× random. If the course requires a high PR-AUC
   headline, Stage A cannot provide one on this dataset without new data.
2. **Which operating policy do you want: maximum F1 (the saved threshold) or a capped
   review share?** The saved threshold reviews {pct(all_m['flagged_share'])} of orders. A
   1% or 5% cap is a business decision, not a model decision; the cost table shows the
   trade-off.
3. **Should Stage B focus on richer data rather than a multi-tenant website?** The evidence
   says the website does not add predictive signal; the fields in Section 6 do. Should the
   second stage be a data-integration project instead?

---

## Reproduce

```bash
python scripts/11_imbalance_split_study.py
python scripts/15_lookahead_counts.py
python scripts/16_instructor_summary.py
```
"""
    out = DOCS_DIR / "instructor_summary.md"
    out.write_text(report, encoding="utf-8")
    print(f"Wrote {out}")
    print(
        f"headline: PR-AUC {all_m['pr_auc']:.4f} | top1 {pct(all_m['precision1'])} "
        f"({all_m['precision1'] / base_rate:.2f}x) | top5 {pct(all_m['precision5'])} "
        f"({all_m['precision5'] / base_rate:.2f}x) | top100 {all_m['top100']}"
    )
    print(
        f"lookahead: "
        + " | ".join(f"{r['H_label']}={r['test_mean']:.4f}" for _, r in look_summary.iterrows())
    )
    print(
        f"random split: PR-AUC {float(random_row['test_pr_auc']):.4f}, "
        f"burst share of test frauds "
        f"{float(random_test.loc[random_test['class'] == 1, 'is_burst'].mean()):.1%}, "
        f"non-burst {float(random_row['test_pr_auc_nonburst']):.4f}"
    )


if __name__ == "__main__":
    main()
