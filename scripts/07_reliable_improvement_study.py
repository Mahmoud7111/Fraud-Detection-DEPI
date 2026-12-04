"""
Script: 07_reliable_improvement_study.py
Purpose: Non-destructive controlled study comparing:
  - Baseline 19 features (Contract C5) vs. candidate point-in-time behavioral features
  - Training with all rows vs. downweighting/excluding the Jan 1-second burst
  - Model families: HistGradientBoosting, RandomForest, LogisticRegression, XGBoost (if installed)
  - Operational review budgets (1%, 5%, 10%, Top-50, Top-100)
  - Rolling-origin expanding-window temporal validation (mean ± std across folds)

Does NOT overwrite models/, data/processed/features.csv, or src/features.py.

Run:
    python scripts/07_reliable_improvement_study.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import FEATURES_CSV, RANDOM_SEED, TRANSACTIONS_MERGED
from src.diagnostics import cohort_flags, instant_purchase_flag
from src.modeling.experiments.xgboost_exp import xgboost_available, xgboost_candidates
from src.modeling.pipeline import NON_FEATURE_COLUMNS, NUMERIC_FEATURE_SET

STUDY_NUMERIC_COLS = NUMERIC_FEATURE_SET | {
    "device_tx_last_1h",
    "device_tx_last_24h",
    "seconds_since_prev_device_tx",
    "ip_tx_last_1h",
    "seconds_since_prev_ip_tx",
    "users_per_ip_subnet16",
    "signup_hour_of_day",
}

logger = logging.getLogger(__name__)

REVIEW_BUDGETS = (0.01, 0.05, 0.10)
TOP_K_BUDGETS = (50, 100)


# ---------------------------------------------------------------------------
# Candidate point-in-time behavioral features (pandas / NumPy only, no SQL)
# ---------------------------------------------------------------------------
def _rolling_prior_stats(
    timestamps_sec: np.ndarray,
    group_keys: np.ndarray,
    order: np.ndarray,
    windows: tuple[int, ...] = (3600, 86400),
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Compute strictly-prior rolling counts, gap since prev, and first-seen flag.

    Rows are processed in ``order`` (sorted by purchase_time, transaction_id).
    A row at position j only sees earlier positions i < j in the same group.
    """
    n = len(timestamps_sec)
    ordered_ts = timestamps_sec[order]
    ordered_keys = group_keys[order]

    # Sort by (group_key, chronological_pos) with mergesort to preserve arrival order
    group_order = np.argsort(ordered_keys, kind="mergesort")
    sorted_keys = ordered_keys[group_order]
    sorted_ts = ordered_ts[group_order]

    win_counts = {w: np.zeros(n, dtype=np.int64) for w in windows}
    gap_prev = np.full(n, np.nan, dtype=np.float64)
    first_seen = np.zeros(n, dtype=np.int64)

    # Walk group slices in O(N)
    start = 0
    while start < n:
        end = start + 1
        key = sorted_keys[start]
        while end < n and sorted_keys[end] == key:
            end += 1

        first_seen[group_order[start]] = 1
        for i in range(start + 1, end):
            orig_pos = group_order[i]
            gap_prev[orig_pos] = float(sorted_ts[i] - sorted_ts[i - 1])

        for w in windows:
            left = start
            for i in range(start, end):
                cutoff = sorted_ts[i] - w
                while left < i and sorted_ts[left] < cutoff:
                    left += 1
                win_counts[w][group_order[i]] = i - left

        start = end

    # Map back from chronological order to original DataFrame row order
    out_counts = {}
    for w, arr in win_counts.items():
        mapped = np.empty(n, dtype=np.int64)
        mapped[order] = arr
        out_counts[w] = mapped

    out_gap = np.empty(n, dtype=np.float64)
    out_gap[order] = gap_prev
    out_first = np.empty(n, dtype=np.int64)
    out_first[order] = first_seen
    return out_counts, out_gap, out_first


def _previous_group_match(
    values: np.ndarray,
    group_keys: np.ndarray,
    order: np.ndarray,
    *,
    equal: bool,
) -> np.ndarray:
    """Compare each row's value against the immediately preceding row in the same group."""
    n = len(values)
    ordered_keys = group_keys[order]
    ordered_vals = values[order]

    group_order = np.argsort(ordered_keys, kind="mergesort")
    sorted_keys = ordered_keys[group_order]
    sorted_vals = ordered_vals[group_order]

    flags = np.zeros(n, dtype=np.int64)
    start = 0
    while start < n:
        end = start + 1
        key = sorted_keys[start]
        while end < n and sorted_keys[end] == key:
            end += 1
        for i in range(start + 1, end):
            same = sorted_vals[i] == sorted_vals[i - 1]
            flags[group_order[i]] = int(same if equal else not same)
        start = end

    out = np.empty(n, dtype=np.int64)
    out[order] = flags
    return out


def _expanding_distinct_users_subnet16(
    ip_int: pd.Series,
    user_id: pd.Series,
    order: np.ndarray,
) -> np.ndarray:
    """Point-in-time distinct users on the /16 IP prefix (ip_int // 65536)."""
    ip_num = cast(pd.Series, pd.to_numeric(cast(pd.Series, ip_int), errors="coerce"))
    subnet = np.where(ip_num.notna(), (ip_num.fillna(0).astype(np.int64) // 65536).astype(str), "MISSING")
    keys = subnet[order]
    users = user_id.to_numpy()[order]
    pair = pd.Series(keys + "\x1f" + users.astype(str))
    first = ~pair.duplicated()
    counts = first.groupby(keys, sort=False).cumsum().to_numpy()
    out = np.empty(len(ip_int), dtype=np.int64)
    out[order] = counts
    return out


def build_candidate_behavioral_features(merged: pd.DataFrame) -> pd.DataFrame:
    """Build strictly point-in-time behavioral candidate features from merged data."""
    purchase = pd.to_datetime(merged["purchase_time"], utc=True)
    signup = pd.to_datetime(merged["signup_time"], utc=True)
    ts_sec = (purchase.astype("int64") // 10**9).to_numpy()
    order = np.lexsort((merged["transaction_id"].to_numpy(), ts_sec))

    dev_keys = merged["device_id"].astype(str).to_numpy()
    dev_counts, dev_gap, dev_first = _rolling_prior_stats(ts_sec, dev_keys, order, windows=(3600, 86400))

    ip_series = cast(pd.Series, pd.to_numeric(cast(pd.Series, merged["ip_int"]), errors="coerce"))
    ip_keys = np.where(ip_series.notna(), ip_series.fillna(-1).astype(np.int64).astype(str), "MISSING")
    ip_counts, ip_gap, _ = _rolling_prior_stats(ts_sec, ip_keys, order, windows=(3600,))
    ip_gap[ip_keys == "MISSING"] = np.nan
    ip_counts[3600][ip_keys == "MISSING"] = 0

    persona_keys = (
        merged["age"].astype(str).str.cat(merged["sex"].astype(str), sep="|").to_numpy()
    )
    same_persona = _previous_group_match(persona_keys, dev_keys, order, equal=True)
    dev_ip_changed = _previous_group_match(ip_keys, dev_keys, order, equal=False)

    return pd.DataFrame(
        {
            "device_tx_last_1h": dev_counts[3600],
            "device_tx_last_24h": dev_counts[86400],
            "seconds_since_prev_device_tx": dev_gap,
            "device_first_seen": dev_first,
            "ip_tx_last_1h": ip_counts[3600],
            "seconds_since_prev_ip_tx": ip_gap,
            "same_persona_prev_device": same_persona,
            "device_ip_changed": dev_ip_changed,
            "users_per_ip_subnet16": _expanding_distinct_users_subnet16(
                cast(pd.Series, merged["ip_int"]), cast(pd.Series, merged["user_id"]), order
            ),
            "signup_hour_of_day": signup.dt.hour.to_numpy(),
        },
        index=merged.index,
    )


# ---------------------------------------------------------------------------
# Operational evaluation at explicit review budgets
# ---------------------------------------------------------------------------
def evaluate_at_budgets(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Evaluate ranking PR-AUC/ROC-AUC plus 1%/5%/10% and Top-50/Top-100 budgets."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    order = np.argsort(y_score)[::-1]
    y_sorted = y_true[order]

    out: dict[str, float | int] = {
        "n": n,
        "positives": int(y_true.sum()),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }
    total_pos = max(int(y_true.sum()), 1)
    for frac in REVIEW_BUDGETS:
        k = max(1, int(round(frac * n)))
        tp = int(y_sorted[:k].sum())
        fp = k - tp
        pct = int(round(frac * 100))
        out[f"p@{pct}pct"] = tp / k
        out[f"r@{pct}pct"] = tp / total_pos
        out[f"tp@{pct}pct"] = tp
        out[f"fp@{pct}pct"] = fp
    for k in TOP_K_BUDGETS:
        tp = int(y_sorted[: min(k, n)].sum())
        out[f"top_{k}"] = tp
    return out


# ---------------------------------------------------------------------------
# Controlled study runner
# ---------------------------------------------------------------------------
def _study_preprocessor(scaler: str | None, cols: list[str]) -> ColumnTransformer:
    num_cols = [c for c in cols if c in STUDY_NUMERIC_COLS]
    bin_cols = [c for c in cols if c not in STUDY_NUMERIC_COLS]
    steps: list = [("imputer", SimpleImputer(strategy="median"))]
    if scaler == "robust":
        steps.append(("scaler", RobustScaler()))
    transformers: list[tuple[str, str | Pipeline, list[str]]] = []
    if num_cols:
        transformers.append(("num", Pipeline(steps), num_cols))
    if bin_cols:
        transformers.append(("bin", "passthrough", bin_cols))
    return ColumnTransformer(transformers=transformers, remainder="passthrough")


def _fit_and_score(
    model,
    scaler: str | None,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    pipe = Pipeline([
        ("preprocessor", _study_preprocessor(scaler, list(X_tr.columns))),
        ("clf", clone(model)),
    ])
    if sample_weight is not None:
        pipe.fit(X_tr, y_tr, clf__sample_weight=sample_weight)
    else:
        pipe.fit(X_tr, y_tr)
    return pipe.predict_proba(X_val)[:, 1]


def _models_to_compare() -> list[tuple[str, object, str | None]]:
    models: list[tuple[str, object, str | None]] = [
        (
            "hgb_balanced",
            HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                min_samples_leaf=50, l2_regularization=1.0,
                class_weight="balanced", random_state=RANDOM_SEED,
            ),
            None,
        ),
        (
            "hgb_unweighted",
            HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                min_samples_leaf=50, l2_regularization=1.0,
                class_weight=None, random_state=RANDOM_SEED,
            ),
            None,
        ),
        (
            "rf_d8_leaf50",
            RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=50,
                class_weight="balanced", n_jobs=-1, random_state=RANDOM_SEED,
            ),
            None,
        ),
        (
            "logreg_C1",
            LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED,
            ),
            "robust",
        ),
    ]
    if xgboost_available():
        for name, xgb in xgboost_candidates(pos_weights=(1.0, 21.0)):
            if "d4_mcw50" in name or "d3_mcw50" in name:
                models.append((name, xgb, None))
    return models


def run_study() -> None:
    """Run the non-destructive controlled comparison on train/valid and rolling folds."""
    feat_df = pd.read_csv(FEATURES_CSV)
    merged_df = pd.read_csv(
        TRANSACTIONS_MERGED,
        parse_dates=["signup_time", "purchase_time"],
        low_memory=False,
    )
    # Align merged_df strictly to feat_df by transaction_id
    merged_aligned = merged_df.set_index("transaction_id").loc[feat_df["transaction_id"]].reset_index()

    base_cols = [c for c in feat_df.columns if c not in NON_FEATURE_COLUMNS]
    cand_df = build_candidate_behavioral_features(merged_aligned)
    full_cand_cols = base_cols + list(cand_df.columns)
    X_all = pd.concat([feat_df[base_cols], cand_df], axis=1)
    y_all = feat_df["class"].to_numpy(dtype=int)
    splits = feat_df["split"].to_numpy()
    is_burst = instant_purchase_flag(merged_aligned).to_numpy()
    cohorts = cohort_flags(merged_aligned)
    purchase_ts = pd.to_datetime(merged_aligned["purchase_time"], utc=True)

    train_mask = splits == "train"
    valid_mask = splits == "valid"

    logger.info(
        "Loaded %d rows | base=%d features | +behavioral=%d features | xgboost=%s",
        len(feat_df), len(base_cols), len(full_cand_cols), xgboost_available(),
    )

    # 1) Main train -> valid comparison: feature set x burst sensitivity x model
    print("\n=== 1. VALIDATION REVIEW-BUDGET COMPARISON (train -> valid) ===")
    header = (
        f"{'Model':<22} {'Features':<11} {'BurstWt':<7} | "
        f"{'PR-AUC':>6} {'ROC':>5} | {'P@1%':>5} {'R@1%':>5} | "
        f"{'P@5%':>5} {'R@5%':>5} | {'P@10%':>5} {'R@10%':>5} | {'Top50/100':>9}"
    )
    print(header)
    print("-" * len(header))

    for feat_label, cols in (("base_19", base_cols), ("+behav_29", full_cand_cols)):
        for burst_wt in (1.0, 0.1, 0.0):
            if burst_wt == 0.0:
                tr_idx = train_mask & (~is_burst)
                sw = None
            elif burst_wt == 1.0:
                tr_idx = train_mask
                sw = None
            else:
                tr_idx = train_mask
                sw = np.where(is_burst[tr_idx], burst_wt, 1.0)

            for m_name, model, scaler in _models_to_compare():
                scores = _fit_and_score(
                    model, scaler, X_all.loc[tr_idx, cols], y_all[tr_idx],
                    X_all.loc[valid_mask, cols], sample_weight=sw,
                )
                m = evaluate_at_budgets(y_all[valid_mask], scores)
                print(
                    f"{m_name:<22} {feat_label:<11} {burst_wt:<7.1f} | "
                    f"{m['pr_auc']:6.4f} {m['roc_auc']:5.3f} | "
                    f"{m['p@1pct']:5.1%} {m['r@1pct']:5.1%} | "
                    f"{m['p@5pct']:5.1%} {m['r@5pct']:5.1%} | "
                    f"{m['p@10pct']:5.1%} {m['r@10pct']:5.1%} | "
                    f"{m['top_50']:>4d}/{m['top_100']:<4d}"
                )

    # 2) Valid cohort breakdown (unaffected vs burst_echo) for HGB
    echo_valid = (cohorts.loc[valid_mask, "device_in_burst"].eq(1) | cohorts.loc[valid_mask, "ip_in_burst"].eq(1)).to_numpy()
    print(f"\nValid cohort sizes: unaffected={(~echo_valid).sum():,}, burst_echo={echo_valid.sum():,}")

    # 3) Rolling-origin expanding temporal validation (mean ± std across 3 pre-test windows)
    print("\n=== 2. ROLLING-ORIGIN TEMPORAL VALIDATION (3 expanding windows, mean ± std) ===")
    cutoffs = [
        ("2015-05-15", "2015-06-30"),
        ("2015-06-30", "2015-08-05"),
        ("2015-08-05", "2015-09-15"),
    ]
    for feat_label, cols in (("base_19", base_cols), ("+behav_29", full_cand_cols)):
        for burst_wt in (1.0, 0.0):
            for m_name, model, scaler in _models_to_compare()[:2]:  # HGB balanced & unweighted
                fold_metrics = []
                for tr_end, val_end in cutoffs:
                    tr_f = (purchase_ts < pd.Timestamp(tr_end, tz="UTC")).to_numpy()
                    if burst_wt == 0.0:
                        tr_f = tr_f & (~is_burst)
                    va_f = (
                        (purchase_ts >= pd.Timestamp(tr_end, tz="UTC"))
                        & (purchase_ts < pd.Timestamp(val_end, tz="UTC"))
                    ).to_numpy()
                    sc = _fit_and_score(model, scaler, X_all.loc[tr_f, cols], y_all[tr_f], X_all.loc[va_f, cols])
                    fold_metrics.append(evaluate_at_budgets(y_all[va_f], sc))
                pr = np.array([fm["pr_auc"] for fm in fold_metrics])
                p5 = np.array([fm["p@5pct"] for fm in fold_metrics])
                r5 = np.array([fm["r@5pct"] for fm in fold_metrics])
                t100 = np.array([fm["top_100"] for fm in fold_metrics])
                print(
                    f"{m_name:<16} {feat_label:<10} burst={burst_wt:.1f} | "
                    f"PR-AUC={pr.mean():.4f}±{pr.std():.4f} | "
                    f"P@5%={p5.mean():.1%}±{p5.std():.1%} | "
                    f"R@5%={r5.mean():.1%}±{r5.std():.1%} | "
                    f"Top100={t100.mean():.1f}±{t100.std():.1f}"
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_study()
