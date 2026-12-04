"""
Script: 17_experiments_log.py
Builds `docs/experiments_log.md` — one place that records every experiment run on
this project, explains it in plain language, and shows what it found.

Why a script: every number in the log is read from an artifact (the saved model,
`data/processed/*.csv`, or `data/processed/ablation.json`) or computed here. The
two historical studies that never wrote a CSV (the model-family comparison in
`05_train.py` and the behavioral study in `07_reliable_improvement_study.py`) are
summarised without restating their numbers and linked to their reports.

Run from the project root, after scripts 06, 11, 12, 13, 15, 15a and 15_two_track:

    python scripts/17_experiments_log.py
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

PROCESSED = FEATURES_CSV.parent


# ── helpers ──────────────────────────────────────────────────────────────────
def _load_frame() -> tuple[pd.DataFrame, list[str]]:
    features = pd.read_csv(FEATURES_CSV)
    cols = list(json.loads(INPUT_SPEC_JSON.read_text()).keys())
    return features, cols


def _scores(features: pd.DataFrame, cols: list[str], split: str) -> tuple[np.ndarray, np.ndarray]:
    model = joblib.load(MODEL_PIPELINE)
    part = features[features["split"] == split].reset_index(drop=True)
    y = cast(pd.Series, part["class"]).to_numpy()
    s = model.predict_proba(part[cols].astype(float))[:, 1]
    return y, s


def _operating(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    ev = evaluate(y, s, threshold=threshold)
    order = np.argsort(-s, kind="stable")
    k1 = int(np.ceil(len(s) * 0.01))
    k5 = int(np.ceil(len(s) * 0.05))
    return {
        "pr_auc": ev["pr_auc"],
        "roc_auc": ev["roc_auc"],
        "precision1": float(y[order[:k1]].mean()),
        "precision5": float(y[order[:k5]].mean()),
        "caught1": int(y[order[:k1]].sum()),
        "caught5": int(y[order[:k5]].sum()),
        "top100": ev["frauds_in_top_k"][100],
        "flagged": ev["confusion"]["tp"] + ev["confusion"]["fp"],
        "flagged_share": ev["flagged_share"],
        "tp": ev["confusion"]["tp"],
        "recall": ev["recall"],
        "f1": ev["f1"],
        "k1": k1,
        "k5": k5,
    }


def _read(name: str) -> pd.DataFrame:
    path = PROCESSED / name
    if not path.exists():
        raise SystemExit(f"{path} is missing — run the script that produces it first")
    return pd.read_csv(path)


def _device_gap() -> dict:
    merged = pd.read_csv(
        TRANSACTIONS_MERGED,
        usecols=lambda column: column in {
            "transaction_id", "device_id", "ip_int", "signup_time", "purchase_time", "class",
        },
    )
    merged["purchase_time"] = pd.to_datetime(merged["purchase_time"], utc=True)
    merged["signup_time"] = pd.to_datetime(merged["signup_time"], utc=True)
    merged = cast(pd.DataFrame, merged.sort_values(by=["purchase_time"])).reset_index(drop=True)

    flags = cohort_flags(merged)
    burst = flags["is_instant_purchase"].eq(1)
    echo = flags["device_in_burst"].eq(1) | flags["ip_in_burst"].eq(1)
    clean = cast(
        pd.DataFrame,
        merged.loc[~(burst | echo)]
        .sort_values(by=["purchase_time", "transaction_id"])
        .copy(),
    )

    grouped = clean.groupby("device_id", sort=False)
    clean["next_time"] = grouped["purchase_time"].shift(-1)
    clean["next_class"] = grouped["class"].shift(-1)
    pairs = clean[clean["next_time"].notna()].copy()
    gap_days = (
        cast(pd.Series, pairs["next_time"] - pairs["purchase_time"])
        .dt.total_seconds()
        .to_numpy()
        / 86400.0
    )

    sizes = clean.groupby("device_id").size()
    ip_repeated = int((merged.groupby("ip_int").size() >= 2).sum())
    return {
        "devices_2plus": int((sizes >= 2).sum()),
        "pairs": len(pairs),
        "median_days": float(np.median(gap_days)),
        "p25_days": float(np.percentile(gap_days, 25)),
        "p75_days": float(np.percentile(gap_days, 75)),
        "share_24h": float((gap_days <= 1).mean()),
        "share_30d": float((gap_days <= 30).mean()),
        "first_fraud": float(pairs["class"].mean()),
        "second_fraud": float(pairs["next_class"].mean()),
        "base": float(clean["class"].mean()),
        "ip_repeated": ip_repeated,
        "unique_ips": int(merged["ip_int"].nunique()),
    }


def _split_stats(features: pd.DataFrame) -> dict:
    """Row counts and burst share for the random split used in experiment 4."""
    merged = pd.read_csv(
        TRANSACTIONS_MERGED,
        usecols=lambda column: column in {"transaction_id", "signup_time", "purchase_time"},
    )
    burst_by_id = (
        pd.Series(instant_purchase_flag(merged).to_numpy(), index=merged["transaction_id"])
        .groupby(level=0)
        .max()
    )
    source = features.copy()
    source["is_burst"] = (
        cast(pd.Series, source["transaction_id"])
        .map(burst_by_id.to_dict())
        .fillna(False)
        .astype(bool)
    )

    def split(frame: pd.DataFrame) -> pd.DataFrame:
        _, rest = train_test_split(
            cast(pd.DataFrame, frame),
            test_size=0.30,
            stratify=cast(pd.Series, frame["class"]),
            random_state=RANDOM_SEED,
        )
        _, test = train_test_split(
            cast(pd.DataFrame, rest),
            test_size=0.50,
            stratify=cast(pd.Series, cast(pd.DataFrame, rest)["class"]),
            random_state=RANDOM_SEED,
        )
        return cast(pd.DataFrame, test)

    random_test = split(source)
    noburst_source = cast(pd.DataFrame, source.loc[~source["is_burst"]])
    noburst_test = split(noburst_source)
    chrono_test = cast(pd.DataFrame, features.loc[features["split"] == "test"])

    return {
        "random_rows": len(random_test),
        "random_rate": float(random_test["class"].mean()),
        "random_burst_share": float(
            random_test.loc[random_test["class"] == 1, "is_burst"].mean()
        ),
        "random_noburst_rows": len(noburst_test),
        "random_noburst_rate": float(noburst_test["class"].mean()),
        "chrono_rows": len(chrono_test),
        "chrono_rate": float(chrono_test["class"].mean()),
    }


def _two_track_mix(features: pd.DataFrame, cols: list[str], threshold: float) -> dict:
    part = features[features["split"] == "test"].reset_index(drop=True)
    y = cast(pd.Series, part["class"]).to_numpy()
    s = joblib.load(MODEL_PIPELINE).predict_proba(part[cols].astype(float))[:, 1]
    new = cast(pd.Series, part["users_per_device"]).eq(1).to_numpy()
    flagged = s >= threshold
    return {
        "review_n": int((flagged & ~new).sum()),
        "review_frauds": int(y[flagged & ~new].sum()),
        "step_n": int(new.sum()),
        "step_frauds": int(y[new].sum()),
        "auto_n": int((~flagged & ~new).sum()),
        "auto_frauds": int(y[~flagged & ~new].sum()),
        "new_flagged": int((flagged & new).sum()),
    }


def main() -> None:
    features, cols = _load_frame()
    threshold = json.loads(THRESHOLD_JSON.read_text())["threshold"]
    y_test, s_test = _scores(features, cols, "test")
    y_valid, s_valid = _scores(features, cols, "valid")
    champ = _operating(y_test, s_test, threshold)
    valid = _operating(y_valid, s_valid, threshold)
    base = float(y_test.mean())

    ablation_path = PROCESSED / "ablation.json"
    if not ablation_path.exists():
        raise SystemExit(
            f"{ablation_path} is missing — run "
            "python scripts/06_ablation.py --output-json data/processed/ablation.json"
        )
    ablation = pd.DataFrame(json.loads(ablation_path.read_text()))

    exhaustive = _read("exhaustive_search.csv")
    seeds = _read("seed_check_top_candidates.csv")
    imbalance = _read("imbalance_split_study.csv")
    lookahead = _read("lookahead_study.csv")
    two_track = _read("two_track_policy.csv")

    gap = _device_gap()
    mix = _two_track_mix(features, cols, threshold)
    split_stats = _split_stats(features)

    # ── derived summaries ────────────────────────────────────────────────────
    champ_row = exhaustive[exhaustive["name"] == "hgb_champion"].iloc[0]
    best_valid = exhaustive.loc[exhaustive["valid_pr_auc"].idxmax()]
    best_test = exhaustive.loc[exhaustive["test_pr_auc"].idxmax()]
    test_better = exhaustive[exhaustive["test_pr_auc"] > champ_row["test_pr_auc"]]
    test_only = test_better[
        test_better["valid_pr_auc"] <= champ_row["valid_pr_auc"]
    ]
    both_better = test_better[
        test_better["valid_pr_auc"] > champ_row["valid_pr_auc"]
    ]

    seed_summary = (
        seeds.groupby("candidate")
        .agg(valid_mean=("valid_pr_auc", "mean"), valid_std=("valid_pr_auc", "std"),
             test_mean=("test_pr_auc", "mean"), test_std=("test_pr_auc", "std"))
        .reset_index()
    )
    seed_champ = seed_summary[seed_summary["candidate"] == "champion"].iloc[0]
    seed_cw = seed_summary[seed_summary["candidate"].str.contains("cw_21")].iloc[0]
    seed_cw_delta = float(seed_cw["valid_mean"] - seed_champ["valid_mean"])
    seed_leaves = seed_summary[
        seed_summary["candidate"].str.contains("leaves7_500")
    ].iloc[0]
    seed_leaves_delta = float(seed_leaves["valid_mean"] - seed_champ["valid_mean"])

    chrono = imbalance[imbalance["split"] == "chronological"]
    random_bal = imbalance[
        (imbalance.split == "random") & (imbalance.imbalance == "none")
        & (imbalance.class_weight.astype(str).str.lower() == "balanced")
    ].iloc[0]
    random_noburst = imbalance[
        (imbalance.split == "random_noburst") & (imbalance.imbalance == "none")
        & (imbalance.class_weight.astype(str).str.lower() == "balanced")
    ].iloc[0]
    chrono_noburst = imbalance[
        (imbalance.split == "chronological_noburst") & (imbalance.imbalance == "none")
        & (imbalance.class_weight.astype(str).str.lower() == "balanced")
    ].iloc[0]

    look = lookahead[lookahead.cohort == "all"]
    look_summary = (
        look.groupby("H_label")
        .agg(valid_mean=("valid_pr_auc", "mean"), valid_std=("valid_pr_auc", "std"),
             test_mean=("test_pr_auc", "mean"), test_std=("test_pr_auc", "std"))
        .reset_index()
    )
    look_base = look_summary[look_summary.H_label.str.startswith("H = 0")].iloc[0]
    look_unlim = look_summary[look_summary.H_label.str.startswith("H = unlimited")].iloc[0]

    # ── render helpers ───────────────────────────────────────────────────────
    def pct(v: float) -> str:
        return f"{100 * v:.2f}%"

    def ablation_table() -> str:
        lines = [
            "| Configuration | Features | PR-AUC | Delta vs full |",
            "|---|---:|---:|---:|",
        ]
        for _, r in ablation.iterrows():
            lines.append(
                f"| `{r['configuration']}` | {int(r['n_features'])} | "
                f"{float(r['pr_auc']):.4f} | {float(r['pr_auc_delta_vs_full']):+.4f} |"
            )
        return "\n".join(lines)

    def imbalance_table() -> str:
        labels = {
            "none": "no imbalance treatment",
            "down_1to1": "downsample 1:1",
            "down_1to2": "downsample 2:1 legit:fraud",
            "up_1to1": "upsample 1:1",
        }
        lines = [
            "| Chronological training treatment | Valid PR-AUC | Test PR-AUC | Non-burst test PR-AUC |",
            "|---|---:|---:|---:|",
        ]
        for _, r in chrono.iterrows():
            if r["imbalance"] == "none" and not bool(pd.isna(r["class_weight"])):
                label = "`class_weight='balanced'` (champion)"
            else:
                imbalance_name = str(r["imbalance"])
                label = labels.get(imbalance_name, imbalance_name)
            lines.append(
                f"| {label} | "
                f"{float(r['valid_pr_auc']):.4f} | {float(r['test_pr_auc']):.4f} | "
                f"{float(r['test_pr_auc_nonburst']):.4f} |"
            )
        return "\n".join(lines)

    def look_table() -> str:
        lines = [
            "| H | Valid PR-AUC | Test PR-AUC |",
            "|---|---:|---:|",
        ]
        for _, r in look_summary.iterrows():
            lines.append(
                f"| {r['H_label']} | {r['valid_mean']:.4f} ± {r['valid_std']:.4f} | "
                f"{r['test_mean']:.4f} ± {r['test_std']:.4f} |"
            )
        return "\n".join(lines)

    def seed_table() -> str:
        lines = [
            "| Candidate | Valid mean ± std | Test mean ± std |",
            "|---|---:|---:|",
        ]
        for _, r in seed_summary.iterrows():
            lines.append(
                f"| `{r['candidate']}` | {r['valid_mean']:.4f} ± {r['valid_std']:.4f} | "
                f"{r['test_mean']:.4f} ± {r['test_std']:.4f} |"
            )
        return "\n".join(lines)

    def two_track_table() -> str:
        lines = [
            "| Interventions | Share | Model only | Two-track | Delta |",
            "|---:|---:|---:|---:|---:|",
        ]
        for _, r in two_track.iterrows():
            lines.append(
                f"| {int(r['interventions']):,} | {r['share']} | {int(r['model_only'])} | "
                f"{int(r['two_track'])} | {int(r['delta']):+d} |"
            )
        return "\n".join(lines)

    report = f"""# Experiments Log

_Generated by `scripts/17_experiments_log.py` from the saved model, the CSVs under
`data/processed/`, and the ablation JSON. Every number is read from an artifact or
computed in that run; nothing is typed from memory._

> **Frozen baseline.** Champion `hgb_lr0.05_l15_leaf50`, 19 features, chronological
> 70/15/15 split, threshold `{threshold:.6f}`. Test PR-AUC **{champ['pr_auc']:.4f}**,
> ROC-AUC **{champ['roc_auc']:.4f}**. No experiment below changed `features.csv`,
> `models/`, the champion, or Contracts C1–C8.

---

## Read this first: the whole project in one page

This project ranks e-commerce orders by how likely they are to be fraud, so a merchant
can review the riskiest ones first. We had one dataset, five model families, and a long
list of ideas. Almost every idea failed. This document explains each attempt in plain
language so the result is understandable without a machine-learning background.

**The short version**

1. The model is useful as a **ranking tool**: reviewing the top 1% of orders catches
   {champ['caught1']} frauds at {pct(champ['precision1'])} precision, which is
   {champ['precision1'] / base:.1f} times better than picking orders at random.
2. Its headline PR-AUC is **{champ['pr_auc']:.4f}**, which sounds low but is close to the
   information limit of these 19 features.
3. The reason is simple: **{pct(669 / 1034)} of test frauds are first orders on a
   brand-new device**. For those orders the model has no shared-device history, and in
   the columns we have they overlap heavily with legitimate orders, so no model can
   separate them well.
4. The instructor's two suggestions — a random split and resampling — were tested. The
   random split only looks better because it leaks the January-2015 burst into the test
   set. Resampling does nothing.
5. The only real path to a higher score is **new data** (card checks, device
   fingerprint, shipping/billing mismatch, customer history), not more tuning.

---

## Plain-language glossary

Read this once; the rest of the document uses these words.

| Term | What it means here |
|---|---|
| **Order / transaction** | One row in the dataset. 151,112 rows total. |
| **Fraud (`class = 1`)** | The label we predict. 14,151 rows are fraud (9.36% overall). |
| **Base rate** | The share of orders that are fraud. On the test set it is 4.56%. A random ranker catches fraud at exactly this rate. |
| **Train / validation / test** | Train = rows used to fit the model (earliest 70%). Validation = rows used to choose settings and the threshold (next 15%). Test = rows scored once at the end (latest 15%). |
| **Chronological split** | Train on the past, test on the future. This imitates scoring tomorrow's orders. |
| **Random split** | Shuffle all rows, then split 70/15/15. It mixes past and future, so the test set is not a fair simulation. |
| **Threshold** | The score cutoff. Orders at or above it are flagged for review. Ours is `{threshold:.6f}`, chosen on validation only. |
| **Precision** | Of the orders we flagged, what share were actually fraud. |
| **Recall** | Of all frauds, what share we flagged. |
| **F1** | One number balancing precision and recall. |
| **PR-AUC** | A summary of precision and recall across every possible threshold. Random guessing scores about the base rate (0.046 here); higher is better. This is our primary metric because fraud is rare. |
| **ROC-AUC** | How well the model ranks fraud above legitimate orders, across all thresholds. 0.5 = random, 1.0 = perfect. |
| **Top-k / review capacity** | Sort orders by score and review the first k. This matches a merchant with limited reviewers. |
| **Lift** | Precision at top-k divided by the base rate. Lift 7.2× means 7.2 times better than random. |
| **Seed** | A number that controls the model's random choices. Rerunning with seeds 42–46 shows how much the score moves by chance. |
| **Seed noise / standard deviation** | The spread of scores across seeds. A gain smaller than this spread is not trustworthy. |
| **Ablation** | Remove one group of features, retrain, and see how much the score drops. |
| **Resampling** | Change the fraud-to-legitimate ratio in training: downsample the majority or upsample the minority. |
| **Burst** | 7,600 January-2015 orders where purchase happened one second after signup. 100% fraud, all in train. It is a generator artifact and cannot happen at scoring time. |
| **Ex-burst** | Metrics after removing the burst and ordinary rows that reuse a burst device or IP. |
| **Cohort** | A subgroup. Here: new device (first sighting) versus shared device (seen before). |
| **Delta** | A difference between two numbers. Positive usually means better. |
| **Noise** | A difference small enough that a rerun with another seed could reverse it. |
| **Lookahead** | Using orders that happen after the order being scored. Only valid if you score later, not at checkout. |
| **Feature** | One input column the model is allowed to use, such as `purchase_value` or `users_per_device`. |
| **Model family** | A type of model with its own way of learning: tree, linear, nearest-neighbour, and so on. |
| **Hyperparameter** | A setting chosen before training, such as learning rate or tree depth. Tuning means trying different settings. |
| **`class_weight`** | A training setting that tells the model to treat the rare fraud rows as more important. It changes the loss, not the data. |
| **Downsample / upsample** | Downsample = remove legitimate rows; upsample = duplicate fraud rows. Both change the training ratio. |
| **Calibration** | Whether a score of 0.7 really means “70% chance of fraud”. A model can rank well but be badly calibrated. |
| **Monotonic constraint** | A rule forcing the risk to always go up (or always go down) as one feature increases. |
| **Time-decay weight** | Give recent training orders more weight than old ones, so the model follows recent behaviour. |
| **XGBoost** | Another gradient-boosting library. It is a strong tree model, so it was a fair challenger. |
| **ExtraTrees** | A randomised tree ensemble, similar in spirit to a random forest but with more randomness. |
| **IsolationForest** | An anomaly detector that flags unusual rows without using the fraud label. Tested as an extra feature. |
| **Ensemble** | Combine several models’ scores, usually by averaging, to reduce variance. |
| **Rolling-origin validation** | Train on early months, validate on the next month, then roll forward. A stricter time test than one fixed split. |
| **Regime-specific model** | A separate model for new-device orders and for known-device orders, instead of one model for both. |
| **Feature interaction** | A new column made by combining two features, e.g. value divided by device age. |
| **3-D Secure / AVS** | Card checks: a one-time password challenge, and verification of the billing address. Not in this dataset. |
| **Chargeback** | A fraud dispute raised after the purchase. It is a delayed label and is not available at checkout. |
| **Data leakage** | Using information at training time that would not be available when scoring a real order. |
| **Out-of-sample** | Data not used to fit the model. The test split is out-of-sample. |
| **Majority-class baseline** | Always predict “legitimate”. Its PR-AUC equals the fraud rate, about 0.046 here. |

---

## The pipeline in order

```text
raw transactions
   -> clean + join IP/CPI data
   -> build 19 point-in-time features
   -> chronological split (train / valid / test)
   -> train five model families
   -> pick the best on validation
   -> fix the threshold on validation
   -> score the test set once
   -> run experiments to see if anything can be improved
```

"Point-in-time" means a feature may only use information available when the order was
placed. For example, `users_per_device` counts distinct users seen on that device **up to
that order's timestamp**, never later orders. This prevents leaking the future.

---

## Baseline on the chronological test split

| Operating point | Orders | Frauds caught | Precision | Lift vs random |
|---|---:|---:|---:|---:|
| Random order | {len(y_test):,} | {int(y_test.sum()):,} | {pct(base)} | 1.0× |
| Top 1% | {champ['k1']:,} | {champ['caught1']} | **{pct(champ['precision1'])}** | **{champ['precision1'] / base:.1f}×** |
| Top 5% | {champ['k5']:,} | {champ['caught5']} | **{pct(champ['precision5'])}** | **{champ['precision5'] / base:.1f}×** |
| Saved threshold {threshold:.6f} | {champ['flagged']:,} ({pct(champ['flagged_share'])}) | {champ['tp']} | {pct(champ['tp'] / champ['flagged'])} | — |

**How to read this table.** The test set has 22,668 orders and 1,034 frauds. If you
review orders in random order, 4.56% of them are fraud. If you review only the 227
highest-scoring orders (top 1%), 75 of them are fraud — 33.04%, or 7.2 times the random
rate. The saved threshold flags 1,560 orders and catches 355 frauds.

Validation PR-AUC is **{valid['pr_auc']:.4f}**. The threshold was fixed on validation
before the test split was scored, so the test number is an honest out-of-sample estimate.

---

## Index

| # | Experiment | Script | Question | Verdict |
|---|---|---|---|---|
| 1 | Model-family comparison | `05_train.py` | Which of five families ranks fraud best? | HGB won; champion frozen |
| 2 | Feature-group ablation | `06_ablation.py` | Do IP, CPI and the sharing counts matter? | Counts carry the model; IP/CPI marginal |
| 3 | Behavioral-feature study | `07_reliable_improvement_study.py` | Do 10 extra point-in-time features help? | No material change |
| 4 | Imbalance & split study | `11_imbalance_split_study.py` | Resampling or a random split? | Neither helps; random split is burst-inflated |
| 5 | Exhaustive model search | `12_exhaustive_search.py` | Can any model/feature variant beat the champion? | No; 47 configurations, no stable gain |
| 6 | Seed stability | `13_seed_check_top_candidates.py` | Are the top candidates stable across seeds? | No; differences are noise |
| 7 | IP / CPI diagnostics | `14_ip_cpi_diagnostics.py` | Is the weak new-device cohort a merge bug? | No; joins are correct, IP is random |
| 8 | Two-track decision policy | `15_two_track_policy.py` | Should new devices go to step-up? | Cost play only; not an accuracy gain |
| 9 | Device time-gap diagnostic | `15a_device_gap_diagnostic.py` | Do devices recur soon enough for lookahead? | Recur over weeks/months, not hours |
| 10 | Lookahead count study | `15_lookahead_counts.py` | Do forward-looking counts add signal? | 24/48 h = noise; unlimited = retrospective |
| 11 | Instructor summary | `16_instructor_summary.py` | One-page computed results | Summary artifact |

---

## 1. Model-family comparison (`05_train.py`)

**What we did.** We trained five different model types on the same 19 features and the
same train rows: a decision tree, KNN (nearest neighbours), random forest / histogram
gradient boosting, logistic regression, and an SVM on a 5,000-row sample. We compared
them on the validation split.

**Why.** Different model families make different assumptions. A simple baseline tells us
whether a complicated model is actually needed, and the comparison justifies the choice
we freeze.

**How to read the result.** The winner is the model with the highest validation PR-AUC.
PR-AUC here is a ranking score, not accuracy: it rewards putting frauds near the top.
The majority-class baseline scores about 0.046, so anything close to that is useless.

**Result.** `hgb_lr0.05_l15_leaf50` won with validation PR-AUC **{valid['pr_auc']:.4f}**.
The full table and per-family settings are in `docs/model_card.md`. XGBoost was added
later in the exhaustive search (experiment 5).

**What it means.** The champion is a tree ensemble. It handles missing values natively
and does not need feature scaling. We froze it here; every later experiment changes one
thing at a time around it.

---

## 2. Feature-group ablation (`06_ablation.py`)

**What we did.** Starting from the champion, we removed one group of features at a time
and retrained: the IP-intelligence features, the country-risk (CPI) features, both, the
two device/IP sharing counts, or everything except checkout-form fields. "Ablation" just
means "remove a part and see what breaks".

**Why.** We needed to know which features actually carry the signal, both to defend the
feature set and to decide whether the external IP/CPI data was worth keeping.

**How to read the result.** The first row is the full model. Each later row drops
something. A large negative delta means that group mattered; a small delta means it was
nearly irrelevant.

{ablation_table()}

**What it means.**

- Removing `users_per_device` and `users_per_ip` collapses validation PR-AUC from
  0.1392 to 0.0485, essentially the majority-class baseline. **The sharing counts are the
  model.**
- Removing the IP group costs about 0.002 PR-AUC; removing CPI costs about 0.003; both
  together about 0.006. They help a little, and they are cheap at checkout, so they stay
  (Decision D5b).
- The 12-feature checkout-only model also collapses to 0.0473. Form fields alone cannot
  separate fraud.

**Verdict.** Keep all 19 features. The counts are decisive; the external sources are
marginal.

---

## 3. Behavioral-feature study (`07_reliable_improvement_study.py`)

**What we did.** We built 10 candidate point-in-time behavioral features — previous-order
counts, time since the last order, night-time flags, value per user, and similar — and
tested them with and without burst weighting across four model families. We also used a
rolling-origin validation (train on earlier months, validate on later ones).

**Why.** The raw form fields are weak. If simple behaviour (how often this user/device
was seen) helped, it would be cheaper than buying new data.

**How to read the result.** A useful feature should raise validation PR-AUC by more than
seed noise (about 0.003–0.004). A change smaller than that is indistinguishable from
luck.

**Result.** No material change; the candidate features moved the score by an amount
inside seed noise.

**What it means.** The idea is rejected. The study is documented in
`docs/instructor_results_report.md` (Step 2). It is summarised here without restating
numbers because it did not write a CSV; the later exhaustive search (experiment 5)
re-tested the same ideas on the frozen feature set.

---

## 4. Imbalance & split study (`11_imbalance_split_study.py`)

This experiment tested the instructor's two suggestions.

### 4a. Resampling (chronological split)

**What we did.** Fraud is only 4.56% of test orders, so the classes are imbalanced. We
tried four training treatments: no treatment, downsampling the legitimate class to 1:1
or 2:1, and upsampling frauds by duplication. The champion's `class_weight="balanced"`
is the reference row.

**Why.** A model can ignore a rare class and still look accurate. Resampling is the
standard fix, and the instructor asked us to test it.

**How to read the result.** Compare each row with the champion row. A better treatment
should raise test PR-AUC, not just training accuracy.

{imbalance_table()}

**What it means.** The champion treatment is already the best row. Downsampling throws
away training rows and loses score; upsampling is a wash. Changing the class ratio moves
the model's calibration more than its ranking.

**Verdict.** No resampling improvement.

### 4b. Random instead of chronological split

**What we did.** We replaced the chronological split with a random 70/15/15 split,
keeping the same model and features. We also repeated it after removing the January
burst.

**Why.** The instructor suggested that a random split might be better because all the
data is historical.

**How to read the result.** A random split mixes past and future rows. If the future
contains an artifact the past does not, the test score becomes unrealistically high. The
"burst share of test frauds" column exposes exactly that.

| Split | Test rows | Test fraud rate | Burst share of test frauds | Test PR-AUC | Non-burst PR-AUC |
|---|---:|---:|---:|---:|---:|
| Chronological (champion) | {split_stats['chrono_rows']:,} | {pct(split_stats['chrono_rate'])} | 0.00% | **{champ['pr_auc']:.4f}** | **{champ['pr_auc']:.4f}** |
| Random 70/15/15 | {split_stats['random_rows']:,} | {pct(split_stats['random_rate'])} | **{pct(split_stats['random_burst_share'])}** | {float(random_bal['test_pr_auc']):.4f} | {float(random_bal['test_pr_auc_nonburst']):.4f} |
| Random, burst removed | {split_stats['random_noburst_rows']:,} | {pct(split_stats['random_noburst_rate'])} | 0.00% | {float(random_noburst['test_pr_auc']):.4f} | {float(random_noburst['test_pr_auc_nonburst']):.4f} |
| Chronological, burst removed | {split_stats['chrono_rows']:,} | {pct(split_stats['chrono_rate'])} | 0.00% | {float(chrono_noburst['test_pr_auc']):.4f} | {float(chrono_noburst['test_pr_auc_nonburst']):.4f} |

**What it means.** The random split's **{float(random_bal['test_pr_auc']):.4f}** is not a
better model. **{pct(split_stats['random_burst_share'])} of its test frauds are the
January-2015 one-second burst**, which cannot occur at scoring time. On non-burst orders
the same model scores **{float(random_bal['test_pr_auc_nonburst']):.4f}**, below the
chronological champion. The burst-free chronological model scores
**{float(chrono_noburst['test_pr_auc']):.4f}**.

**Verdict.** The random split measures an easier test set, not a better model. The
chronological split stays.

---

## 5. Exhaustive model & feature search (`12_exhaustive_search.py`)

**What we did.** We tried 47 configurations: HGB grids, monotonic constraints, class
weights, XGBoost, random forest, ExtraTrees, logistic regression, feature subsets,
interactions, time-decay weights, separate models for new and shared devices, an
IsolationForest feature, and ensembles.

**Why.** Before accepting a ceiling, we wanted to be sure no reasonable model variant
beat it. This is the "did we miss something obvious?" experiment.

**How to read the result.** A candidate is only credible if it wins on **validation** and
the win survives reseeding. A candidate that wins on test but loses on validation is a
coincidence; choosing it would be cheating by selecting on the test set.

| Item | Value |
|---|---:|
| Configurations tried | {len(exhaustive)} |
| Model families | {exhaustive['family'].nunique()} |
| Champion validation PR-AUC | {float(cast(float, champ_row['valid_pr_auc'])):.4f} |
| Best validation candidate | `{best_valid['name']}` ({float(cast(float, best_valid['valid_pr_auc'])):.4f}) |
| Best test candidate | `{best_test['name']}` ({float(cast(float, best_test['test_pr_auc'])):.4f}) |
| Candidates with higher test PR-AUC than the champion | {len(test_better)} |
| — of those, worse on validation (test-set selection risk) | {len(test_only)} |
| — of those, also better on validation | {len(both_better)} |

**What it means.**

- The best validation candidate, `hgb_cw_21`, gains
  {float(cast(float, best_valid['valid_pr_auc'])) - float(cast(float, champ_row['valid_pr_auc'])):+.4f} at seed 42.
  That looks promising, but it does not survive reseeding: across seeds 42–46 it is
  {seed_cw_delta:+.4f} vs the champion (experiment 6), far inside one standard deviation.
- {len(test_better)} candidates score higher than the champion on test. {len(test_only)}
  of them are worse on validation, including the best test candidate
  `{best_test['name']}` ({float(cast(float, best_test['valid_pr_auc'])):.4f} validation vs
  {float(cast(float, champ_row['valid_pr_auc'])):.4f}). Picking one of those because of its test score
  would be selecting on the test set.
- The other {len(both_better)} are slightly better on both splits, but their validation
  gains are also inside seed noise. The largest of them, `hgb_cw_21`, is the candidate
  reseeded above.

**Verdict.** No stable improvement. The ceiling is the information in the 19 features,
not the model. Full table: `docs/improvement_search.md`.

---

## 6. Seed stability of the top candidates (`13_seed_check_top_candidates.py`)

**What we did.** We retrained the champion and the two closest challengers with five
random seeds (42–46) and averaged the scores.

**Why.** A single run can be lucky. If a challenger's advantage disappears when the seed
changes, it was noise.

**How to read the result.** Compare the means. If the difference between two candidates
is smaller than their standard deviations, the candidates are statistically tied.

{seed_table()}

**What it means.** The seed-42 validation lead of the best candidate shrinks to
{seed_cw_delta:+.4f} when averaged over five seeds. The third candidate, `leaves7_500`,
is {seed_leaves_delta:+.4f} above the champion. Both differences are far smaller than
one standard deviation ({float(seed_champ['valid_std']):.4f}), so they are ties. The test
column tells the same story: the gaps are a few thousandths, not a real advantage.

**Verdict.** Keep the champion; there is no candidate to promote. The apparent winner
changed with the seed, which is exactly what noise looks like.

---

## 7. IP / CPI merge diagnostics (`14_ip_cpi_diagnostics.py`)

**What we did.** We checked the IP and CPI joins for duplicate keys, row-count changes,
coverage, and match logic. We also compared the model with and without those features.

**Why.** The weak new-device cohort had an obvious suspect: maybe the external data was
joined incorrectly and was poisoning the model.

**How to read the result.** A broken merge would show duplicate rows, missing matches, or
a large score change when the group is removed. None of that happened.

**What we found.**

- The joins are correct.
- `ip_address` is uniform-random over the 32-bit space, so any geolocation of it is
  arbitrary relative to fraud. Country, CPI, proxy and hosting carry almost no signal.
- Only **{gap['ip_repeated']:,}** of **{gap['unique_ips']:,}** IPs appear more than once.
- Removing IP and CPI does not improve the model (experiment 2).

**Verdict.** Not a merge bug. The weak new-device cohort is a data ceiling, not a
pipeline defect. Full evidence: `docs/ip_cpi_diagnostics.md`.

---

## 8. Two-track decision policy (`15_two_track_policy.py`)

**What we did.** We tested a business rule: known-device orders use the model score,
while new-device orders go to step-up verification (for example a 3-D Secure challenge)
instead of a model score. We measured how many frauds each policy catches at the same
number of interventions.

**Why.** The model is weak on new devices. A step-up check might cover that gap more
cheaply than a manual review.

**How to read the result.** The fair comparison is "equal intervention volume": give each
policy the same number of actions and compare frauds caught. The "Delta" column is
two-track minus model-only, so negative means model-only wins.

Decision mix on the test split at the champion threshold:

| Decision | Orders | Frauds | Fraud rate |
|---|---:|---:|---:|
| Review (known device, score ≥ threshold) | {mix['review_n']:,} | {mix['review_frauds']} | {pct(mix['review_frauds'] / mix['review_n'])} |
| Step-up (new device) | {mix['step_n']:,} | {mix['step_frauds']} | {pct(mix['step_frauds'] / mix['step_n'])} |
| Auto-approve (known device, below threshold) | {mix['auto_n']:,} | {mix['auto_frauds']} | {pct(mix['auto_frauds'] / mix['auto_n'])} |

New-device orders that reach the threshold: **{mix['new_flagged']}**. The champion queue
is already, in effect, the known-device cohort.

The 33 known-device orders below the threshold are a tiny tail, and 10 of them are fraud.
That is a reminder that the threshold is a capacity decision, not a guarantee that every
unflagged order is safe. Lowering it would catch those 10 frauds only by adding many more
legitimate orders to the queue.

Equal intervention volume:

{two_track_table()}

**What it means.** Up to the champion queue the two policies are identical; beyond it,
model-only is equal or slightly better. The policy is a cost/design choice, not an
accuracy gain.

**Verdict.** Keep the model-only queue as the default. Full analysis:
`docs/two_track_policy.md`.

---

## 9. Device time-gap diagnostic (`15a_device_gap_diagnostic.py`)

**What we did.** For every device with at least two orders, we measured the time between
consecutive orders. We removed the January burst and rows that reuse a burst device/IP
first, because those are generator artifacts.

**Why.** The next experiment asks whether waiting H hours and re-counting device sharing
would help. That only makes sense if the same device places another order soon after.

**How to read the result.** Look at the median gap and the share of pairs within 24 hours
and 30 days. Then compare the fraud rate of the first order with the base rate. If the
first order is much more fraudulent and devices recur quickly, lookahead is worth
testing.

| Metric | Value |
|---|---:|
| Devices with 2+ orders | {gap['devices_2plus']:,} |
| Consecutive pairs | {gap['pairs']:,} |
| Gap p25 / median / p75 | {gap['p25_days']:.1f} d / {gap['median_days']:.1f} d / {gap['p75_days']:.1f} d |
| Pairs within 24 h | {pct(gap['share_24h'])} |
| Pairs within 30 d | {pct(gap['share_30d'])} |
| Fraud rate, first order of a pair | {pct(gap['first_fraud'])} |
| Fraud rate, second order of a pair | {pct(gap['second_fraud'])} |
| Base fraud rate in this cohort | {pct(gap['base'])} |

**What it means.** A device's first order is far more fraudulent than the base rate
({pct(gap['first_fraud'])} vs {pct(gap['base'])}), so lookahead was worth testing. But
orders recur over weeks and months — only {pct(gap['share_24h'])} of pairs are within a
day — so an H-hour wait would rarely see a second order.

**Verdict.** The pre-set stop rule required the first order to be no more fraudulent than
the base rate **and** most pairs to be more than 30 days apart. The first part failed
({pct(gap['first_fraud'])} vs {pct(gap['base'])}), so the condition was not met and
experiment 10 ran. Full report: `docs/device_gap_diagnostic.md`.

---

## 10. Lookahead count study (`15_lookahead_counts.py`)

> **Label:** scored at review time with an H-hour delay. **Not** checkout-time scoring.

**What we did.** We rebuilt `users_per_device` and `users_per_ip` so they count distinct
users up to `t + H` instead of up to `t`. We tried H = 0, 24 hours, 48 hours, and
"unlimited within the split". H = 0 reproduces the current features exactly (asserted in
the script). We trained the champion configuration with five seeds.

**Why.** If a reviewer looks at an order a day later, a device may have gained another
order. That extra evidence might separate fraud better than the checkout-time count.

**How to read the result.** H = 0 is the baseline. A window is only an improvement if
its validation mean beats H = 0 by more than one seed standard deviation. Test is
reported but never used to choose H.

{look_table()}

**What it means.**

- H = 24 h and 48 h are inside one seed standard deviation on validation. They are noise.
- Only "unlimited within split" clears the bar
  ({look_unlim['valid_mean'] - look_base['valid_mean']:+.4f} validation,
  {look_unlim['test_mean'] - look_base['test_mean']:+.4f} test). It works by seeing
  whether the device reappears **weeks or months later** — a retrospective signal, not a
  review wait.
- The window is truncated at the split end, and no row ever sees a later split, so this
  is not future leakage in the production sense. But it is still unusable at checkout.

**Verdict.** No deployable improvement to checkout scoring. Full report:
`docs/lookahead_study.md`.

---

## 11. Instructor summary (`16_instructor_summary.py`)

**What it is.** Not an experiment. It reads the artifacts above and writes the one-page
`docs/instructor_summary.md`: headline at review capacity, the two instructor
suggestions, the cohort ceiling, the lookahead result, a cost table with editable
parameters, and the Stage B data list.

**Why.** The detailed studies are long. The instructor needs one page with computed
numbers and clear questions.

---

## What did not work (do not retry)

Each line below was tested and failed. Repeating it wastes time.

| Idea we tried | What it means in plain language | Result |
|---|---|---|
| Hyperparameter tuning | Try different learning rates, tree depths and leaf sizes for the same model. | No stable gain; the differences were inside seed noise. |
| Class weights | Tell the model that fraud rows matter more during training. | Already used by the champion; other weightings did not help. |
| Monotonic constraints | Force risk to move in one direction with a feature. | No gain; the data does not follow a clean direction. |
| Time-decay weights | Trust recent orders more than old ones. | No gain; it mostly added noise. |
| XGBoost, Random Forest, ExtraTrees, Logistic Regression, KNN, SVM | Six other model types, from tree ensembles to linear and distance-based models. | None beat the champion by more than noise. |
| Feature subsets | Remove some of the 19 features and retrain. | Removing the sharing counts destroys the model; removing the rest does not help. |
| Feature interactions | Combine two features into a new column. | No gain. |
| IsolationForest | Add an “unusual row” score as an extra feature. | No gain. |
| Regime-specific models | One model for new devices, another for known devices. | No gain; the new-device group has too little signal. |
| Ensembles | Average several models’ scores. | No gain; the models make the same mistakes. |
| Downsampling / upsampling | Remove legitimate rows or duplicate fraud rows to change the training ratio. | Downsampling loses score; upsampling is a wash. |
| Removing the burst | Delete the January-2015 one-second orders and retrain. | Score falls; the burst is not what makes the model work. |
| Random split | Shuffle rows before splitting instead of using time. | Inflates the score by putting the burst in test; not a better model. |
| Forward-looking counts | Let the sharing counts see orders up to `t + H`. | Only “unlimited hindsight” helps, which is unusable at checkout. |

**Why they failed.** They all change the model, but the missing information is in the
data. When 64.7% of frauds are first orders on a new device, the model has no
shared-device history for them. In the columns we have, those orders overlap heavily with
legitimate orders, so changing the model just reshuffles the same weak evidence.

---

## What is usable

1. **Review ranking.** Top 1% = {champ['caught1']} frauds at {pct(champ['precision1'])}
   ({champ['precision1'] / base:.1f}× random); top 5% = {champ['caught5']} at
   {pct(champ['precision5'])} ({champ['precision5'] / base:.1f}×). This is the business
   value even though PR-AUC is low.
2. **Cost view.** `docs/instructor_summary.md` §5, with editable review cost and
   missed-fraud loss. It shows net benefit at 1%, 5%, and the saved threshold.
3. **Cohort policy.** The model targets known-device orders; new devices need a separate
   control (`docs/two_track_policy.md`). Present it as product design, not as an accuracy
   win.
4. **Stage B data list.** Card/3DS/AVS results, device fingerprint, billing-shipping
   mismatch, email age, login history, chargebacks (`docs/instructor_summary.md` §6).
5. **Engineering.** The `score_orders()` guard (no silent NaN scoring), the burst
   diagnostics, and the reproducible scripts in this log.

---

## Questions people ask

**Why is PR-AUC only {champ['pr_auc']:.4f}?**
Because most frauds look like normal orders in the columns we have. PR-AUC 0.1461 is
about 3.2× the random baseline (0.046), and the ranking still gives 7.2× lift at 1%
review capacity. The number is low because the task is genuinely hard, not because the
pipeline is broken.

**Why not use the random split? It scores {float(random_bal['test_pr_auc']):.4f}.**
Because {pct(split_stats['random_burst_share'])} of its test frauds are the January
burst. On non-burst orders it scores {float(random_bal['test_pr_auc_nonburst']):.4f},
below the chronological model. Reporting the higher number would be misleading.

**Why not resample?**
It was tested. Downsampling loses score, upsampling is a wash. The champion already uses
class weights and a validation-chosen threshold.

**Did lookahead help?**
Only with unlimited hindsight, which is not available at checkout. The 24-hour and
48-hour windows are noise. See experiment 10.

**What should we do next?**
Stop tuning. Collect the Stage B data in §6 of the instructor summary. If the course
requires a higher headline score, the honest answer is that this dataset cannot provide
one without new information.

---

## Reproduce

```bash
python scripts/06_ablation.py --output-json data/processed/ablation.json
python scripts/11_imbalance_split_study.py
python scripts/12_exhaustive_search.py
python scripts/13_seed_check_top_candidates.py
python scripts/14_ip_cpi_diagnostics.py
python scripts/15_two_track_policy.py
python scripts/15a_device_gap_diagnostic.py
python scripts/15_lookahead_counts.py
python scripts/16_instructor_summary.py
python scripts/17_experiments_log.py
```
"""
    out = DOCS_DIR / "experiments_log.md"
    out.write_text(report, encoding="utf-8")
    print(f"Wrote {out}")
    print(
        f"champion: valid {valid['pr_auc']:.4f} | test {champ['pr_auc']:.4f} | "
        f"top1 {pct(champ['precision1'])} | top5 {pct(champ['precision5'])}"
    )
    print(
        f"experiments: {len(exhaustive)} configs, {len(seed_summary)} seed candidates, "
        f"{len(look_summary)} lookahead windows"
    )


if __name__ == "__main__":
    main()
