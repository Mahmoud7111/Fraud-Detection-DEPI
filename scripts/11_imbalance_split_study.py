"""
Script: 11_imbalance_split_study.py
Task: instructor follow-up (Test_new branch only — not part of the frozen contracts)

Tests two suggestions on the same champion model:

1. Resampling the training set (downsample the majority / upsample the minority).
2. Replacing the chronological split with a random 70/15/15 split.

Nothing here changes `models/`, `features.csv`, or any contract. The model,
features, and evaluation function are the same ones used by the champion; only
the training rows and the split assignment change.

Run from the project root:

    python scripts/11_imbalance_split_study.py

The report prints a markdown table and also writes

    data/processed/imbalance_split_study.csv

so the numbers can be pasted into the discussion. `data/` is git-ignored.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import FEATURES_CSV, RANDOM_SEED, TRANSACTIONS_MERGED
from src.diagnostics import instant_purchase_flag
from src.evaluation import evaluate
from src.modeling.pipeline import (
    NON_FEATURE_COLUMNS,
    build_preprocessor,
    choose_threshold,
)

# Champion configuration (src/modeling/experiments/random_forest.py).
CHAMPION_PARAMS = dict(
    max_iter=250,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=50,
    l2_regularization=1.0,
    random_state=RANDOM_SEED,
)

# (name, resampling strategy, class_weight)
CONFIGS = [
    ("none", "none", "balanced"),      # current champion treatment
    ("none", "none", None),            # no imbalance treatment at all
    ("down_1to1", "down_1to1", None),  # majority cut to 50/50
    ("down_1to2", "down_1to2", None),  # majority cut to 2 legit : 1 fraud
    ("up_1to1", "up_1to1", None),      # fraud duplicated to 50/50
]


def load_frame() -> tuple[pd.DataFrame, list[str]]:
    """features.csv plus an `is_burst` column, and the list of model features."""
    df = pd.read_csv(FEATURES_CSV)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]

    tx = pd.read_csv(
        TRANSACTIONS_MERGED,
        usecols=lambda column: column in {"transaction_id", "signup_time", "purchase_time"},
    )
    burst = instant_purchase_flag(tx)
    burst_by_id = cast(
        pd.Series,
        pd.Series(burst.to_numpy(), index=tx["transaction_id"]).groupby(level=0).max(),
    )
    transaction_ids = cast(pd.Series, df["transaction_id"])
    df["is_burst"] = transaction_ids.map(burst_by_id).fillna(False).astype(bool)
    return df, feature_cols


def split_frame(df: pd.DataFrame, strategy: str) -> dict[str, pd.DataFrame]:
    """Return train/valid/test frames for a split strategy."""
    if strategy in {"chronological", "chronological_noburst"}:
        source = cast(pd.DataFrame, df.loc[~df["is_burst"]]) if strategy == "chronological_noburst" else df
        return {
            tag: cast(pd.DataFrame, source.loc[source["split"] == tag].copy())
            for tag in ("train", "valid", "test")
        }

    source = cast(pd.DataFrame, df.loc[~df["is_burst"]]) if strategy == "random_noburst" else df
    train, rest = train_test_split(
        source, test_size=0.30, stratify=source["class"], random_state=RANDOM_SEED
    )
    rest = cast(pd.DataFrame, rest)
    valid, test = train_test_split(
        rest, test_size=0.50, stratify=rest["class"], random_state=RANDOM_SEED
    )
    return {
        "train": cast(pd.DataFrame, train.copy()),
        "valid": cast(pd.DataFrame, valid.copy()),
        "test": cast(pd.DataFrame, test.copy()),
    }


def resample(
    X: pd.DataFrame, y: pd.Series, strategy: str, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.Series]:
    """Resample the training rows only. Valid/test are never touched."""
    if strategy == "none":
        return X, y

    pos, neg = y == 1, y == 0
    X_pos, y_pos = cast(pd.DataFrame, X.loc[pos]), cast(pd.Series, y.loc[pos])
    X_neg, y_neg = cast(pd.DataFrame, X.loc[neg]), cast(pd.Series, y.loc[neg])

    if strategy == "down_1to1":
        X_neg = X_neg.sample(n=len(y_pos), random_state=seed)
        y_neg = y_neg.loc[X_neg.index]
    elif strategy == "down_1to2":
        X_neg = X_neg.sample(n=2 * len(y_pos), random_state=seed)
        y_neg = y_neg.loc[X_neg.index]
    elif strategy == "up_1to1":
        X_pos = X_pos.sample(n=len(y_neg), replace=True, random_state=seed)
        y_pos = y_pos.loc[X_pos.index]
    else:
        raise ValueError(f"Unknown resampling strategy: {strategy}")

    X_out = pd.concat([X_pos, X_neg]).sample(frac=1.0, random_state=seed)
    y_out = y.loc[X_out.index]
    return cast(pd.DataFrame, X_out), cast(pd.Series, y_out)


def top_share(y_true: np.ndarray, scores: np.ndarray, share: float) -> tuple[int, int, float]:
    """(k, frauds caught, precision) in the top `share` of ranked rows."""
    k = int(np.ceil(len(scores) * share))
    order = np.argsort(-scores, kind="stable")[:k]
    caught = int(y_true[order].sum())
    return k, caught, caught / k


def run_one(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_burst: np.ndarray,
    resample_strategy: str,
    class_weight,
    seed: int = RANDOM_SEED,
) -> dict:
    X_fit, y_fit = resample(X_train, y_train, resample_strategy, seed=seed)

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(
            scaler=None, feature_cols=list(X_fit.columns)
        )),
        ("clf", HistGradientBoostingClassifier(
            class_weight=class_weight, **{**CHAMPION_PARAMS, "random_state": seed}
        )),
    ])
    pipeline.fit(X_fit, y_fit)

    valid_scores = pipeline.predict_proba(X_valid)[:, 1]
    test_scores = pipeline.predict_proba(X_test)[:, 1]
    y_test_arr = np.asarray(y_test)

    valid_metrics = evaluate(y_valid, valid_scores)
    test_metrics = evaluate(y_test, test_scores)

    # Same threshold rule as the champion: best F1 within 5% of validation orders.
    threshold = choose_threshold(y_valid, valid_scores, max_flagged_share=0.05)
    flagged = test_scores >= threshold
    tp = int(((y_test_arr == 1) & flagged).sum())
    fp = int(((y_test_arr == 0) & flagged).sum())
    fn = int(((y_test_arr == 1) & ~flagged).sum())
    flag_precision = tp / (tp + fp) if tp + fp else 0.0
    flag_recall = tp / (tp + fn) if tp + fn else 0.0

    nonburst = ~test_burst
    nonburst_pr_auc = (
        average_precision_score(y_test_arr[nonburst], test_scores[nonburst])
        if nonburst.sum() else float("nan")
    )
    k1, caught1, prec1 = top_share(y_test_arr, test_scores, 0.01)
    k5, caught5, prec5 = top_share(y_test_arr, test_scores, 0.05)

    return {
        "split": name,
        "imbalance": resample_strategy,
        "class_weight": str(class_weight),
        "train_rows": len(X_fit),
        "train_fraud_%": 100 * float(np.mean(y_fit)),
        "valid_pr_auc": valid_metrics["pr_auc"],
        "test_pr_auc": test_metrics["pr_auc"],
        "test_pr_auc_nonburst": nonburst_pr_auc,
        "test_roc_auc": test_metrics["roc_auc"],
        "top1_%_precision": 100 * prec1,
        "top1_%_frauds": caught1,
        "top5_%_precision": 100 * prec5,
        "top5_%_frauds": caught5,
        "flag5_%_precision": 100 * flag_precision,
        "flag5_%_recall": 100 * flag_recall,
        "test_burst_%": 100 * float(np.mean(test_burst)),
        "test_frauds": int(y_test_arr.sum()),
    }


def main() -> None:
    df, feature_cols = load_frame()
    print(f"features: {len(feature_cols)} | rows: {len(df):,} | burst rows: {int(df['is_burst'].sum()):,}")

    rows = []
    plans = [
        ("chronological", "none", "balanced"),
        ("chronological", "none", None),
        ("chronological", "down_1to1", None),
        ("chronological", "down_1to2", None),
        ("chronological", "up_1to1", None),
        ("random", "none", "balanced"),
        ("random", "none", None),
        ("random", "down_1to1", None),
        ("random", "down_1to2", None),
        ("random", "up_1to1", None),
        ("random_noburst", "none", "balanced"),
        # Burst removed first, then rebalance and/or random-split.
        ("chronological_noburst", "none", "balanced"),
        ("chronological_noburst", "down_1to1", None),
        ("chronological_noburst", "down_1to2", None),
        ("chronological_noburst", "up_1to1", None),
        ("random_noburst", "down_1to1", None),
        ("random_noburst", "down_1to2", None),
        ("random_noburst", "up_1to1", None),
    ]

    for split_name, resample_name, class_weight in plans:
        parts = split_frame(df, split_name)
        train, valid, test = parts["train"], parts["valid"], parts["test"]

        print(
            f"\n[{split_name}] resample={resample_name} cw={class_weight} | "
            f"train={len(train):,} valid={len(valid):,} test={len(test):,} | "
            f"test fraud={test['class'].mean():.3%} burst={test['is_burst'].mean():.2%}"
        )

        row = run_one(
            split_name,
            cast(pd.DataFrame, train.loc[:, feature_cols]), cast(pd.Series, train["class"]),
            cast(pd.DataFrame, valid.loc[:, feature_cols]), cast(pd.Series, valid["class"]),
            cast(pd.DataFrame, test.loc[:, feature_cols]), cast(pd.Series, test["class"]),
            test["is_burst"].to_numpy(),
            resample_name, class_weight,
        )
        rows.append(row)
        print(
            f"  valid PR-AUC {row['valid_pr_auc']:.4f} | test PR-AUC {row['test_pr_auc']:.4f} "
            f"| non-burst {row['test_pr_auc_nonburst']:.4f} | ROC {row['test_roc_auc']:.4f} "
            f"| top1% {row['top1_%_precision']:.1f}% top5% {row['top5_%_precision']:.1f}%"
        )

    results = pd.DataFrame(rows)
    out = FEATURES_CSV.parent / "imbalance_split_study.csv"
    results.to_csv(out, index=False)

    shown = results.copy()
    for col in shown.columns:
        if shown[col].dtype.kind == "f":
            shown[col] = shown[col].round(4)

    print("\n\n## Results\n")
    columns = list(shown.columns)
    print("| " + " | ".join(columns) + " |")
    print("|" + "|".join("---" for _ in columns) + "|")
    for _, record in shown.iterrows():
        print("| " + " | ".join(str(record[column]) for column in columns) + " |")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
