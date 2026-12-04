"""
Script: 10_export_dashboard_snapshot.py
Task: T6.4 (deployment support) / T6.1

Writes `dashboard/output/snapshot.json`: every number the historical dashboard
and its "Model results" tab show, computed from the real data with the same
functions the live page uses.

Why: `data/` is git-ignored, so the deployed dashboard has no transactions.
The snapshot is small (~a few hundred KB at most) and is committed, so the
public page shows the same figures as a local run.

Run from the project root:

    python scripts/10_export_dashboard_snapshot.py

Rebuild it whenever the data or the model changes, and commit the result.
"""
import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from dashboard import analysis as an
from dashboard import snapshot as snap
from src.config import (
    FEATURES_CSV,
    MODEL_PIPELINE,
    THRESHOLD_JSON,
    TRANSACTIONS_CLEAN,
    TRANSACTIONS_MERGED,
)

TOP_ROWS = 20


def _records(frame: pd.DataFrame) -> list[dict]:
    """JSON-safe records (numpy scalars -> python)."""
    out = []
    for row in frame.to_dict(orient="records"):
        out.append({key: snap._plain(value) for key, value in row.items()})
    return out


def model_block() -> dict:
    """The T6.1 numbers, or {} when the model or the split file is missing."""
    if not (MODEL_PIPELINE.exists() and THRESHOLD_JSON.exists() and FEATURES_CSV.exists()):
        print("SKIP model block (model or features.csv missing)")
        return {}

    import json

    import joblib

    from src.evaluation import evaluate
    from src.modeling.pipeline import load_splits

    threshold = float(json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))["threshold"])
    _, _, _, _, X_test, y_test = load_splits()
    scores = joblib.load(MODEL_PIPELINE).predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, scores, threshold=threshold)

    ids = cast(pd.DataFrame, pd.read_csv(
        FEATURES_CSV,
        usecols=lambda column: column in {"transaction_id", "split"},
    ))
    test_ids = cast(pd.Series, ids.loc[ids["split"] == "test", "transaction_id"]).to_numpy()
    results = pd.DataFrame(
        {
            "transaction_id": test_ids,
            "class": np.asarray(y_test).astype(int),
            "risk_score": np.asarray(scores, dtype=float),
        }
    )
    results["flagged"] = results["risk_score"] >= threshold

    frauds = int((results["class"] == 1).sum())
    caught = int(((results["class"] == 1) & results["flagged"]).sum())
    flagged = int(results["flagged"].sum())
    missed = cast(pd.DataFrame, results.loc[(results["class"] == 1) & ~results["flagged"]])

    print(
        f"model: PR-AUC={metrics['pr_auc']:.4f} threshold={threshold:.6f} "
        f"flagged={flagged:,} caught={caught:,}/{frauds:,}"
    )
    return {
        "threshold": threshold,
        "metrics": metrics,
        "frauds": frauds,
        "caught": caught,
        "flagged": flagged,
        "flagged_rows": _records(
            cast(pd.DataFrame, results.loc[results["flagged"]])
            .sort_values("risk_score", ascending=False, kind="stable")
            .head(TOP_ROWS)
        ),
        "missed_rows": _records(
            missed.sort_values("risk_score", ascending=False, kind="stable").head(TOP_ROWS)
        ),
    }


def main() -> None:
    source = next((p for p in (TRANSACTIONS_MERGED, TRANSACTIONS_CLEAN) if p.exists()), None)
    if source is None:
        raise SystemExit(
            "No transactions file found. Run scripts/03_build_dataset.py first."
        )

    df = an.load_transactions(source)
    payload = snap.build(an, df, model=model_block(), source_name=source.name)
    path = snap.save(payload)

    size_kb = path.stat().st_size / 1024
    tables = ", ".join(sorted(payload["tables"]))
    print(f"rows read: {len(df):,} from {source.name}")
    print(f"tables: {tables}")
    print(f"snapshot: {path} ({size_kb:.0f} KB)")
    print("Commit dashboard/output/snapshot.json so the deployed page can use it.")


if __name__ == "__main__":
    main()
