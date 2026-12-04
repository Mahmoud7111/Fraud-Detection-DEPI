"""
Script: 06_ablation.py
Task: T5.3 — dedicated IP and CPI ablation study
Owner: Dev B (T5.3), reviewed by Dev C

The existing full-vs-checkout comparison in ``scripts/05_train.py`` changes
several feature groups at once. This script isolates each external source so
decision D5 ("do IP and CPI features earn their place?") can be answered
feature-group by feature-group.

Design:
* one model only — the Stage A champion ``hgb_lr0.05_l15_leaf50`` — so the
  only thing that changes between runs is the feature set;
* the same chronological train/valid split and the same ``fit_experiment()``
  harness used by every T5.2 experiment;
* validation metrics only. The test split is reserved for the single T5.5
  evaluation of the selected model (see ``docs/evaluation_plan.md``);
* every run is logged to the ``fraud-detection`` MLflow experiment.

Feature groups (Contract C5 names, docs/features.md):
    IP     : ip_lookup_ok, is_proxy, is_hosting
    CPI    : cpi_score, cpi_matched
    COUNTS : users_per_device, users_per_ip   (point-in-time shared-device/IP)

Configurations:
    full              all 19 features
    no_ip             16 — drop the IP-intelligence group
    no_cpi            17 — drop the country-risk group
    no_ip_no_cpi      14 — drop both external sources
    no_counts         17 — drop the point-in-time count group (context)
    checkout_only     12 — drop IP + CPI + counts (matches --feature-mode checkout)

Run:
    python scripts/06_ablation.py
    python scripts/06_ablation.py --output-json ablation.json
"""
from typing import cast

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow
import pandas as pd

from src.modeling.experiments.random_forest import random_forest_candidates
from src.modeling.pipeline import fit_experiment, load_splits

logger = logging.getLogger(__name__)

IP_FEATURES = ["ip_lookup_ok", "is_proxy", "is_hosting"]
CPI_FEATURES = ["cpi_score", "cpi_matched"]
COUNT_FEATURES = ["users_per_device", "users_per_ip"]

CONFIGURATIONS = {
    "full": [],
    "no_ip": IP_FEATURES,
    "no_cpi": CPI_FEATURES,
    "no_ip_no_cpi": IP_FEATURES + CPI_FEATURES,
    "no_counts": COUNT_FEATURES,
    "checkout_only": IP_FEATURES + CPI_FEATURES + COUNT_FEATURES,
}

CHAMPION_NAME = "hgb_lr0.05_l15_leaf50"


def _champion():
    """The exact Stage A champion from the T5.2 tree-ensemble sweep."""
    candidates = dict(random_forest_candidates())
    if CHAMPION_NAME not in candidates:
        raise KeyError(
            f"Champion {CHAMPION_NAME!r} is no longer produced by "
            "src/modeling/experiments/random_forest.py — update CHAMPION_NAME."
        )
    return candidates[CHAMPION_NAME]


def _metrics_row(name: str, features: list[str], metrics: dict) -> dict:
    return {
        "configuration": name,
        "n_features": len(features),
        "dropped": sorted(set(CONFIGURATIONS[name])),
        "pr_auc": round(metrics["pr_auc"], 4),
        "roc_auc": round(metrics["roc_auc"], 4),
        "f1": round(metrics["f1"], 4),
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "flagged_share": round(metrics["flagged_share"], 4),
        "frauds_in_top_10": metrics["frauds_in_top_k"][10],
        "frauds_in_top_50": metrics["frauds_in_top_k"][50],
        "frauds_in_top_100": metrics["frauds_in_top_k"][100],
    }


def run_ablation() -> list[dict]:
    """Fit the champion once per feature configuration and return the table."""
    X_train, y_train, X_valid, y_valid, _, _ = load_splits()
    all_features = list(X_train.columns)
    mlflow.set_experiment("fraud-detection")

    rows: list[dict] = []
    full_pr_auc: float | None = None

    for name, dropped in CONFIGURATIONS.items():
        keep = [feature for feature in all_features if feature not in dropped]
        missing = [feature for feature in dropped if feature not in all_features]
        if missing:
            raise ValueError(f"{name}: features not present in features.csv: {missing}")
        if not keep:
            raise ValueError(f"{name}: no features left to train on")

        logger.info(
            "Ablation %-14s | %2d features | dropped: %s",
            name, len(keep), ", ".join(sorted(dropped)) or "none",
        )
        _, _, metrics = fit_experiment(
            f"ablation_{name}",
            _champion(),
            cast(pd.DataFrame, X_train.loc[:, keep]),
            y_train,
            cast(pd.DataFrame, X_valid.loc[:, keep]),
            y_valid,
            scaler=None,
            extra_params={
                "champion": CHAMPION_NAME,
                "ablation": name,
                "n_features": len(keep),
            },
        )
        row = _metrics_row(name, keep, metrics)
        if name == "full":
            full_pr_auc = row["pr_auc"]
        row["pr_auc_delta_vs_full"] = (
            round(row["pr_auc"] - full_pr_auc, 4) if full_pr_auc is not None else 0.0
        )
        rows.append(row)

    return rows


def print_table(rows: list[dict]) -> None:
    """Print a markdown table that can be pasted into docs/model_card.md."""
    headers = [
        "Configuration", "Features", "PR-AUC", "Delta PR-AUC", "ROC-AUC",
        "F1@0.5", "Precision", "Recall", "Flagged", "Top-10/50/100",
    ]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        print(
            "| {configuration} | {n_features} | {pr_auc:.4f} | {pr_auc_delta_vs_full:+.4f} | "
            "{roc_auc:.4f} | {f1:.4f} | {precision:.4f} | {recall:.4f} | "
            "{flagged_share:.2%} | {frauds_in_top_10}/{frauds_in_top_50}/{frauds_in_top_100} |".format(**row)
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path to write the ablation rows as JSON.",
    )
    args = parser.parse_args()

    results = run_ablation()
    print("\n## T5.3 ablation results (validation split, champion = "
          f"`{CHAMPION_NAME}`)\n")
    print_table(results)

    if args.output_json:
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info("Ablation results written to %s", args.output_json)
