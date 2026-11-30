"""
Validate and score orders for the Stage A app (task T6.3).

Owner: Dev E   Reviewer: Dev B

Plain Python, no Streamlit import, so it is tested without the UI
(tests/test_app_runner.py).

How it works
------------
1. ``app.validation`` (Dev C) checks every row. Rows with a blocking problem
   are NOT scored. They stay in the result with the problem text in ``error``,
   because a row is never dropped (Contract C7).
2. The remaining rows go to ``src.scoring.score_orders`` (Dev C) when a trained
   model exists in ``models/``.
3. While ``models/fraud_pipeline.joblib`` does not exist, every valid row gets
   a placeholder ``risk_score = 0.5`` and ``rank`` is left empty, so nobody can
   mistake the demo for real output. The app shows a banner in that mode.
4. If the model exists but scoring fails, the rows get an error message.
   Placeholder scores are never shown in place of a failed model.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from app.validation import validate_headers, validate_rows

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "fraud_pipeline.joblib"
SAMPLE_BATCH = ROOT / "app" / "sample_batch.csv"

MAX_ROWS = 10_000  # keeps the free hosting tier responsive
PLACEHOLDER_SCORE = 0.5
RESULT_COLUMNS = ["order_ref", "risk_score", "rank", "review_flag", "error"]

# validation.py messages that are warnings: the pipeline fixes the value itself.
_WARNING_PREFIXES = ("age outside",)

NO_MODEL_NOTE = (
    "No trained model found in models/. Scores are placeholders (0.5) and ranking is "
    "switched off. Use this only to check the interface."
)


# --------------------------------------------------------------------------
# Reading and preparing
# --------------------------------------------------------------------------
def model_available() -> bool:
    return MODEL_FILE.exists()


def read_orders(source) -> pd.DataFrame:
    """Read an uploaded CSV (bytes, file object or path). Column names are stripped."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    orders = pd.read_csv(source, encoding="utf-8-sig", skipinitialspace=True)
    orders.columns = [str(column).strip() for column in orders.columns]
    return orders


def ensure_order_ref(orders: pd.DataFrame) -> pd.DataFrame:
    """Copy with a clean 0..n-1 index and a non-empty ``order_ref`` on every row."""
    out = orders.reset_index(drop=True).copy()
    fallback = pd.Series([f"ROW-{i + 1:04d}" for i in range(len(out))], dtype="string")
    if "order_ref" in out.columns:
        refs = out["order_ref"].astype("string").str.strip()
        out["order_ref"] = refs.where(refs.notna() & (refs != ""), fallback).astype(str)
    else:
        out.insert(0, "order_ref", fallback.astype(str))
    return out


def _blocks_scoring(problem_text: str) -> bool:
    parts = [part.strip() for part in problem_text.split(";") if part.strip()]
    return any(not part.startswith(_WARNING_PREFIXES) for part in parts)


def describe_problems(orders: pd.DataFrame) -> pd.DataFrame:
    """Rows with any validation message: row (1-based), order_ref, problems, blocks_scoring."""
    orders = ensure_order_ref(orders)
    columns = ["row", "order_ref", "problems", "blocks_scoring"]
    if validate_headers(orders):
        return pd.DataFrame(columns=columns)
    checked = validate_rows(orders)
    table = pd.DataFrame(
        {
            "row": checked["row"] + 1,
            "order_ref": orders["order_ref"],
            "problems": checked["problems"],
        }
    )
    table = table[table["problems"] != ""].copy()
    table["blocks_scoring"] = table["problems"].map(_blocks_scoring)
    return table[columns].reset_index(drop=True)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def _placeholder(orders: pd.DataFrame) -> pd.DataFrame:
    n = len(orders)
    return pd.DataFrame(
        {
            "risk_score": [PLACEHOLDER_SCORE] * n,
            "review_flag": [False] * n,
            "error": [""] * n,
        }
    )


def _score_with_model(ready: pd.DataFrame) -> pd.DataFrame:
    from src.scoring import score_orders  # imported here so the app opens without a model

    scored = score_orders(ready.reset_index(drop=True))
    if len(scored) != len(ready):
        raise ValueError(f"scorer returned {len(scored)} rows for {len(ready)} orders")
    return scored.reset_index(drop=True)


def run_scoring(orders: pd.DataFrame, use_model: bool | None = None) -> tuple[pd.DataFrame, dict]:
    """Validate and score a batch. Returns (results, info). Never drops a row.

    ``use_model=None`` means: use the model when ``models/fraud_pipeline.joblib`` exists.
    """
    orders = ensure_order_ref(orders)
    n = len(orders)
    want_model = model_available() if use_model is None else use_model
    info = {"mode": "model" if want_model else "placeholder", "note": "", "rows": n}

    result = pd.DataFrame(
        {
            "order_ref": orders["order_ref"].to_numpy(),
            "risk_score": np.full(n, np.nan),
            "review_flag": np.zeros(n, dtype=bool),
            "error": [""] * n,
        }
    )

    header_problems = validate_headers(orders)
    if header_problems:
        blocked = np.ones(n, dtype=bool)
        problems = ["; ".join(header_problems)] * n
        info["note"] = "The file is missing required columns, so no row was scored."
    else:
        problems = validate_rows(orders)["problems"].tolist()
        blocked = np.array([_blocks_scoring(text) for text in problems], dtype=bool)

    for i in np.flatnonzero(blocked):
        result.at[i, "error"] = problems[i]

    ready_idx = np.flatnonzero(~blocked)
    if len(ready_idx):
        ready = orders.iloc[ready_idx].drop(columns=["class"], errors="ignore")
        if want_model:
            try:
                scored = _score_with_model(ready)
            except Exception as exc:  # the model is there but failed: show the failure, not fake scores
                message = f"scoring failed: {type(exc).__name__}: {exc}"
                for i in ready_idx:
                    result.at[i, "error"] = message
                info["note"] = f"The model could not score this batch ({type(exc).__name__}: {exc})."
                scored = None
        else:
            scored = _placeholder(ready)
            info["note"] = NO_MODEL_NOTE
        if scored is not None:
            result.loc[ready_idx, "risk_score"] = pd.to_numeric(scored["risk_score"], errors="coerce").to_numpy()
            result.loc[ready_idx, "review_flag"] = scored["review_flag"].fillna(False).astype(bool).to_numpy()
            result.loc[ready_idx, "error"] = scored["error"].fillna("").astype(str).to_numpy()

    if info["mode"] == "placeholder":
        result["rank"] = pd.array([pd.NA] * n, dtype="Int64")  # equal scores carry no ranking
    else:
        result["rank"] = result["risk_score"].rank(ascending=False, method="min").astype("Int64")

    result = result[RESULT_COLUMNS].copy()
    if "class" in orders.columns:
        result["actual_class"] = orders["class"].to_numpy()  # demo files only: the true label
    result = result.sort_values("rank", kind="stable", na_position="last").reset_index(drop=True)

    info["scored"] = int(result["risk_score"].notna().sum())
    info["flagged"] = int(result["review_flag"].sum())
    info["with_errors"] = int((result["error"] != "").sum())
    return result, info