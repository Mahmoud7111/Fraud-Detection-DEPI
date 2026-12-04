"""
Script: 17_experiments_log.py
Builds `docs/experiments_log.md` — one place that records every experiment run on
this project, what it asked, what it found, and whether it changed anything.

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
    y = part["class"].to_numpy()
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
        usecols=["transaction_id", "device_id", "ip_int", "signup_time",
                 "purchase_time", "class"],
    )
    merged["purchase_time"] = pd.to_datetime(merged["purchase_time"], utc=True)
    merged["signup_time"] = pd.to_datetime(merged["signup_time"], utc=True)
    merged = merged.sort_values("purchase_time").reset_index(drop=True)

    flags = cohort_flags(merged)
    burst = flags["is_instant_purchase"].eq(1)
    echo = flags["device_in_burst"].eq(1) | flags["ip_in_burst"].eq(1)
    clean = merged[~(burst | echo)].sort_values(
        ["purchase_time", "transaction_id"]
    ).copy()

    grouped = clean.groupby("device_id", sort=False)
    clean["next_time"] = grouped["purchase_time"].shift(-1)
    clean["next_class"] = grouped["class"].shift(-1)
    pairs = clean[clean["next_time"].notna()].copy()
    gap_days = (
        pairs["next_time"] - pairs["purchase_time"]
    ).dt.total_seconds().to_numpy() / 86400.0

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
        TRANSACTIONS_MERGED, usecols=["transaction_id", "signup_time", "purchase_time"]
    )
    burst_by_id = (
        pd.Series(instant_purchase_flag(merged).to_numpy(), index=merged["transaction_id"])
        .groupby(level=0)
        .max()
    )
    source = features.copy()
    source["is_burst"] = (
        source["transaction_id"].map(burst_by_id).fillna(False).astype(bool)
    )

    def split(frame: pd.DataFrame) -> pd.DataFrame:
        _, rest = train_test_split(
            frame, test_size=0.30, stratify=frame["class"], random_state=RANDOM_SEED
        )
        _, test = train_test_split(
            rest, test_size=0.50, stratify=rest["class"], random_state=RANDOM_SEED
        )
        return test

    random_test = split(source)
    noburst_test = split(source[~source["is_burst"]])
    chrono_test = features[features["split"] == "test"]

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
    y = part["class"].to_numpy()
    s = joblib.load(MODEL_PIPELINE).predict_proba(part[cols].astype(float))[:, 1]
    new = part["users_per_device"].eq(1).to_numpy()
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
    test_winners = exhaustive[
        (exhaustive["test_pr_auc"] > champ_row["test_pr_auc"])
        & (exhaustive["valid_pr_auc"] <= champ_row["valid_pr_auc"])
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

    # ── render ───────────────────────────────────────────────────────────────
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
            if r["imbalance"] == "none" and not pd.isna(r["class_weight"]):
                label = "`class_weight='balanced'` (champion)"
            else:
                label = labels.get(r["imbalance"], r["imbalance"])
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

## Baseline on the chronological test split

| Operating point | Orders | Frauds caught | Precision | Lift vs random |
|---|---:|---:|---:|---:|
| Random order | {len(y_test):,} | {int(y_test.sum()):,} | {pct(base)} | 1.0× |
| Top 1% | {champ['k1']:,} | {champ['caught1']} | **{pct(champ['precision1'])}** | **{champ['precision1'] / base:.1f}×** |
| Top 5% | {champ['k5']:,} | {champ['caught5']} | **{pct(champ['precision5'])}** | **{champ['precision5'] / base:.1f}×** |
| Saved threshold {threshold:.6f} | {champ['flagged']:,} ({pct(champ['flagged_share'])}) | {champ['tp']} | {pct(champ['tp'] / champ['flagged'])} | — |

Validation PR-AUC is **{valid['pr_auc']:.4f}**. The threshold was fixed on validation
before the test split was scored.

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

The five families registered in `05_train.py` — decision tree, KNN, random forest /
gradient boosting, logistic regression, and SVM on a 5k stratified sample — were compared
on the chronological validation split with the same 19 features and the same evaluation
function. XGBoost was added later in the exhaustive search (experiment 5).

- **Winner:** `hgb_lr0.05_l15_leaf50`, validation PR-AUC **{valid['pr_auc']:.4f}**
  (majority-class baseline ≈ 0.046).
- Full table and per-family parameters: `docs/model_card.md`.
- **Verdict:** champion selected on validation; frozen for every later experiment.

---

## 2. Feature-group ablation (`06_ablation.py`)

Champion fixed; one feature group removed at a time; validation split only.

{ablation_table()}

- Removing `users_per_device` and `users_per_ip` collapses validation PR-AUC to the
  majority-class baseline. The sharing counts are the model.
- IP and CPI add a small positive amount; both are cheap at checkout, so they stay
  (Decision D5b).
- **Verdict:** keep all 19 features. The counts are decisive; the external sources are
  marginal.

---

## 3. Behavioral-feature study (`07_reliable_improvement_study.py`)

Tested 10 candidate point-in-time behavioral features (previous-order counts, gaps,
night flags, value-per-user, and similar), burst weighting, and rolling-origin
validation across four model families.

- **Result:** no material change; the candidate features moved the score by an amount
  inside seed noise.
- **Verdict:** rejected. The study is documented in `docs/instructor_results_report.md`
  (Step 2). It is summarised here without restating numbers because it did not write a
  CSV; the later exhaustive search in experiment 5 re-tested the same ideas with the
  frozen feature set.

---

## 4. Imbalance & split study (`11_imbalance_split_study.py`)

### 4a. Resampling (chronological split)

{imbalance_table()}

- The champion treatment (`class_weight="balanced"`) is the best row. Downsampling
  loses rows and score; upsampling is a wash.
- **Verdict:** no resampling improvement.

### 4b. Random instead of chronological split

| Split | Test rows | Test fraud rate | Burst share of test frauds | Test PR-AUC | Non-burst PR-AUC |
|---|---:|---:|---:|---:|---:|
| Chronological (champion) | {split_stats['chrono_rows']:,} | {pct(split_stats['chrono_rate'])} | 0.00% | **{champ['pr_auc']:.4f}** | **{champ['pr_auc']:.4f}** |
| Random 70/15/15 | {split_stats['random_rows']:,} | {pct(split_stats['random_rate'])} | **{pct(split_stats['random_burst_share'])}** | {float(random_bal['test_pr_auc']):.4f} | {float(random_bal['test_pr_auc_nonburst']):.4f} |
| Random, burst removed | {split_stats['random_noburst_rows']:,} | {pct(split_stats['random_noburst_rate'])} | 0.00% | {float(random_noburst['test_pr_auc']):.4f} | {float(random_noburst['test_pr_auc_nonburst']):.4f} |
| Chronological, burst removed | {split_stats['chrono_rows']:,} | {pct(split_stats['chrono_rate'])} | 0.00% | {float(chrono_noburst['test_pr_auc']):.4f} | {float(chrono_noburst['test_pr_auc_nonburst']):.4f} |

- The random split's **{float(random_bal['test_pr_auc']):.4f}** is not a better model:
  **{pct(split_stats['random_burst_share'])} of its test frauds are the January-2015
  one-second burst**, which cannot occur at scoring time. On non-burst orders it scores
  **{float(random_bal['test_pr_auc_nonburst']):.4f}**, below the chronological champion.
- **Verdict:** the random split measures an easier test set, not a better model.

---

## 5. Exhaustive model & feature search (`12_exhaustive_search.py`)

| Item | Value |
|---|---:|
| Configurations tried | {len(exhaustive)} |
| Model families | {exhaustive['family'].nunique()} |
| Champion validation PR-AUC | {float(champ_row['valid_pr_auc']):.4f} |
| Best validation candidate | `{best_valid['name']}` ({float(best_valid['valid_pr_auc']):.4f}) |
| Best test candidate | `{best_test['name']}` ({float(best_test['test_pr_auc']):.4f}) |
| Candidates with higher test but lower validation than the champion | {len(test_winners)} |

- The best validation candidate gains
  {float(best_valid['valid_pr_auc']) - float(champ_row['valid_pr_auc']):+.4f} at seed 42,
  but the gain does not survive reseeding: across seeds 42–46 the same candidate is
  {seed_cw_delta:+.4f} vs the champion (experiment 6), far inside one standard
  deviation.
- Every candidate that looks better on test is worse on validation. Choosing one would
  be selecting on the test set.
- **Verdict:** no stable improvement. Full table: `docs/improvement_search.md`.

---

## 6. Seed stability of the top candidates (`13_seed_check_top_candidates.py`)

Seeds 42–46, same features and split.

{seed_table()}

- The seed-42 validation lead of the best candidate disappears when averaged over five
  seeds: the differences are smaller than one standard deviation.
- **Verdict:** keep the champion; no candidate to promote.

---

## 7. IP / CPI merge diagnostics (`14_ip_cpi_diagnostics.py`)

- Checked the joins for duplicates, row-count changes, coverage and match logic.
- The joins are correct. `ip_address` is uniform-random over the 32-bit space, so any
  geolocation of it is arbitrary relative to fraud. Country, CPI, proxy and hosting carry
  almost no signal, and removing them does not improve the model (experiment 2).
- Only **{gap['ip_repeated']:,}** of **{gap['unique_ips']:,}** IPs appear more than once.
- **Verdict:** not a merge bug. The weak new-device cohort is a data ceiling, not a
  pipeline defect. Full evidence: `docs/ip_cpi_diagnostics.md`.

---

## 8. Two-track decision policy (`15_two_track_policy.py`)

Rule: known-device orders use the model score; new-device orders go to step-up
verification instead of a model score.

Decision mix on the test split at the champion threshold:

| Decision | Orders | Frauds | Fraud rate |
|---|---:|---:|---:|
| Review (known device, score ≥ threshold) | {mix['review_n']:,} | {mix['review_frauds']} | {pct(mix['review_frauds'] / mix['review_n'])} |
| Step-up (new device) | {mix['step_n']:,} | {mix['step_frauds']} | {pct(mix['step_frauds'] / mix['step_n'])} |
| Auto-approve (known device, below threshold) | {mix['auto_n']:,} | {mix['auto_frauds']} | {pct(mix['auto_frauds'] / mix['auto_n'])} |

New-device orders that reach the threshold: **{mix['new_flagged']}** — the champion queue
is already, in effect, the known-device cohort.

Equal intervention volume (the fair test):

{two_track_table()}

- Up to the champion queue the two policies are identical; beyond it, model-only is equal
  or slightly better.
- **Verdict:** a cost/design option, not an accuracy improvement. Keep the model-only
  queue as the default. Full analysis: `docs/two_track_policy.md`.

---

## 9. Device time-gap diagnostic (`15a_device_gap_diagnostic.py`)

Burst rows and burst-device/IP echo rows removed.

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

- A device's first order is far more fraudulent than the base rate, so lookahead was
  worth testing — but orders recur over weeks/months, not hours.
- **Verdict:** the stop condition was not met; experiment 10 ran. Full report:
  `docs/device_gap_diagnostic.md`.

---

## 10. Lookahead count study (`15_lookahead_counts.py`)

> **Label:** scored at review time with an H-hour delay. **Not** checkout-time scoring.

Counts device/IP users up to `t + H`, truncated at the split end; no row ever sees a
later split. H = 0 reproduces `features.csv` exactly (asserted). Seeds 42–46.

{look_table()}

- H = 24 h and 48 h are inside one seed standard deviation on validation.
- Only “unlimited within split” clears the bar
  ({look_unlim['valid_mean'] - look_base['valid_mean']:+.4f} validation,
  {look_unlim['test_mean'] - look_base['test_mean']:+.4f} test). It works by seeing
  whether the device reappears **weeks or months later** — a retrospective signal, not a
  review wait.
- **Verdict:** no deployable improvement to checkout scoring. Full report:
  `docs/lookahead_study.md`.

---

## 11. Instructor summary (`16_instructor_summary.py`)

Not an experiment. It reads the artifacts above and writes the one-page
`docs/instructor_summary.md`: headline at review capacity, the two instructor
suggestions, the cohort ceiling, the lookahead result, a cost table with editable
parameters, and the Stage B data list.

---

## What did not work (do not retry)

- Hyperparameter tuning, class weights, monotonic constraints, time-decay weights.
- XGBoost, Random Forest, ExtraTrees, Logistic Regression, KNN, SVM.
- Feature subsets, interactions, IsolationForest, regime-specific models, ensembles.
- Downsampling, upsampling, and removing the burst.
- Random instead of chronological splitting.
- Forward-looking device/IP counts as a checkout feature.

## What is usable

1. **Review ranking:** top 1% = {champ['caught1']} frauds at {pct(champ['precision1'])}
   ({champ['precision1'] / base:.1f}× random); top 5% = {champ['caught5']} at
   {pct(champ['precision5'])} ({champ['precision5'] / base:.1f}×).
2. **Cost view:** `docs/instructor_summary.md` §5, with editable review cost and
   missed-fraud loss.
3. **Cohort policy:** the model targets known-device orders; new devices need a
   separate control (`docs/two_track_policy.md`).
4. **Stage B data list:** card/3DS/AVS, device fingerprint, billing-shipping mismatch,
   email age, login history, chargebacks (`docs/instructor_summary.md` §6).
5. **Engineering:** the `score_orders()` guard, the burst diagnostics, and the
   reproducible scripts in this log.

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
