"""
Script: 13_seed_check_top_candidates.py
Purpose: Follow-up to 12_exhaustive_search.py. The exhaustive sweep selected on
validation and found only tiny differences between the champion and the top HGB
variants. This script repeats the top candidates across random seeds 42-46 to see
whether any validation gain is stable, and reports the held-out test score for
each seed.

Candidates (all on the frozen 19 features, chronological split):
  - champion      : max_iter=250, lr=0.05, leaves=15, min_samples_leaf=50, l2=1.0,
                    class_weight="balanced"      (valid 0.1392 / test 0.1461)
  - cw_21         : same, class_weight={0:1, 1:21} (valid 0.1437 / test 0.1466)
  - leaves7_500   : max_iter=500, lr=0.05, leaves=7, min_samples_leaf=100
                                                 (valid 0.1402 / test 0.1471)

Nothing is overwritten. Run from the project root:

    python scripts/13_seed_check_top_candidates.py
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

from src.config import FEATURES_CSV, RANDOM_SEED
from src.evaluation import evaluate
from src.modeling.pipeline import NON_FEATURE_COLUMNS, build_preprocessor


def top1_precision(y_true, scores) -> float:
    k = int(np.ceil(len(scores) * 0.01))
    order = np.argsort(-scores, kind="stable")[:k]
    return float(np.asarray(y_true)[order].mean())


def main() -> None:
    df = pd.read_csv(FEATURES_CSV)
    features = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    train = df[df["split"] == "train"]
    valid = df[df["split"] == "valid"]
    test = df[df["split"] == "test"]

    X_tr, y_tr = train[features], train["class"]
    X_va, y_va = valid[features], valid["class"]
    X_te, y_te = test[features], test["class"]

    base = dict(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
    )
    candidates: dict[str, dict[str, Any]] = {
        "champion": dict(base, class_weight="balanced"),
        "cw_21": dict(base, class_weight={0: 1, 1: 21}),
        "leaves7_500": dict(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=100,
            l2_regularization=1.0,
            class_weight="balanced",
        ),
    }

    rows = []
    for name, params in candidates.items():
        for seed in range(RANDOM_SEED, RANDOM_SEED + 5):
            pipe = Pipeline(
                [
                    ("preprocessor", build_preprocessor(scaler=None, feature_cols=features)),
                    ("clf", HistGradientBoostingClassifier(random_state=seed, **params)),
                ]
            )
            pipe.fit(X_tr, y_tr)
            va_scores = pipe.predict_proba(X_va)[:, 1]
            te_scores = pipe.predict_proba(X_te)[:, 1]
            rows.append(
                {
                    "candidate": name,
                    "seed": seed,
                    "valid_pr_auc": evaluate(y_va, va_scores)["pr_auc"],
                    "test_pr_auc": evaluate(y_te, te_scores)["pr_auc"],
                    "test_top1_%": 100 * top1_precision(y_te, te_scores),
                }
            )
            print(
                f"{name:12s} seed={seed} valid={rows[-1]['valid_pr_auc']:.4f} "
                f"test={rows[-1]['test_pr_auc']:.4f} top1={rows[-1]['test_top1_%']:.1f}%"
            )

    frame = pd.DataFrame(rows)
    summary = cast(pd.DataFrame, frame.groupby("candidate").agg(
        valid_mean=("valid_pr_auc", "mean"),
        valid_std=("valid_pr_auc", "std"),
        test_mean=("test_pr_auc", "mean"),
        test_std=("test_pr_auc", "std"),
        top1_mean=("test_top1_%", "mean"),
    ))
    summary["valid_mean"] = summary["valid_mean"].round(4)
    summary["valid_std"] = summary["valid_std"].round(4)
    summary["test_mean"] = summary["test_mean"].round(4)
    summary["test_std"] = summary["test_std"].round(4)
    summary["top1_mean"] = summary["top1_mean"].round(2)

    print("\n## Mean across seeds 42-46\n")
    print(summary.to_string())
    out = FEATURES_CSV.parent / "seed_check_top_candidates.csv"
    frame.to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
