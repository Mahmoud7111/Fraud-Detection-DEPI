"""
Precomputed dashboard snapshot — deployment fallback (T6.4).

The dashboard normally reads `data/processed/transactions_merged.csv`, but
`data/` is git-ignored, so a deployed checkout has no transactions. This module
stores every number the dashboard shows in one small JSON file that IS
committed:

    dashboard/output/snapshot.json

`scripts/10_export_dashboard_snapshot.py` builds it from the real data using
`dashboard/analysis.py` and `src/evaluation.py` — the same code paths the live
page uses — so the deployed figures cannot drift from the local ones.

Nothing here is a model input. The rates are descriptive history.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from src.config import DASHBOARD_OUT_DIR

SNAPSHOT_JSON = DASHBOARD_OUT_DIR / "snapshot.json"
TABLE_COLUMNS = ["group", "orders", "frauds", "fraud_rate", "low_n"]

# name in the snapshot -> (analysis function, argument or None)
TABLE_CALLS = {
    "browser": ("by_category", "browser"),
    "source": ("by_category", "source"),
    "sex": ("by_category", "sex"),
    "age": ("by_age", None),
    "purchase_value": ("by_purchase_value", None),
    "signup_gap": ("by_signup_gap", None),
    "hour": ("by_hour", None),
    "month": ("by_month", None),
    "device_sharing": ("by_device_sharing", None),
    "country": ("by_country", None),
    "proxy": ("by_flag", "proxy"),
    "hosting": ("by_flag", "hosting"),
    "cpi": ("by_cpi", None),
}

# Tables that only exist when the merged file is the input.
MERGED_ONLY = {"country", "proxy", "hosting", "cpi"}


def _plain(value):
    """Make a value JSON-safe (numpy scalars, pandas timestamps)."""
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def build_tables(analysis, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every table the dashboard draws, from the same analysis functions."""
    out: dict[str, pd.DataFrame] = {}
    for name, (func, arg) in TABLE_CALLS.items():
        if name in MERGED_ONLY and not {"country", "proxy", "hosting", "cpi_score"} & set(df.columns):
            continue
        if func == "by_flag" and arg not in df.columns:
            continue
        if func == "by_country" and "country" not in df.columns:
            continue
        table = getattr(analysis, func)(df) if arg is None else getattr(analysis, func)(df, arg)
        out[name] = table
    return out


def build(analysis, df: pd.DataFrame, *, model: dict | None = None, source_name: str = "") -> dict:
    """The snapshot payload: overview, every table, and the model results."""
    overview = {key: _plain(value) for key, value in analysis.overview(df).items()}
    tables = {}
    for name, table in build_tables(analysis, df).items():
        clean = table.copy()
        clean["orders"] = clean["orders"].astype(int)
        clean["frauds"] = clean["frauds"].astype(int)
        clean["fraud_rate"] = clean["fraud_rate"].astype(float)
        clean["low_n"] = clean["low_n"].astype(bool)
        records = cast(Any, clean.loc[:, TABLE_COLUMNS]).to_dict(orient="records")
        tables[name] = cast(list[dict], records)
    return {"source": source_name, "overview": overview, "tables": tables, "model": model or {}}


def save(payload: dict, path: Path | str = SNAPSHOT_JSON) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def load(path: Path | str = SNAPSHOT_JSON) -> dict | None:
    """Read the snapshot, restoring DataFrames and timestamps. None when absent."""
    path = Path(path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    overview = payload.get("overview", {})
    for key in ("first_purchase", "last_purchase"):
        if overview.get(key):
            overview[key] = pd.Timestamp(overview[key])
    payload["tables"] = {
        name: pd.DataFrame(rows, columns=pd.Index(TABLE_COLUMNS))
        for name, rows in payload.get("tables", {}).items()
    }
    return payload
