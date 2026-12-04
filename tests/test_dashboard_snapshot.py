"""Tests for dashboard/snapshot.py (T6.4 deployment fallback).

The snapshot is what the deployed dashboard reads instead of the git-ignored
data files, so it must reproduce the live analysis exactly.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dashboard import analysis as an
from dashboard import snapshot as snap


def _frame(tmp_path: Path, rows: list[dict]) -> pd.DataFrame:
    path = tmp_path / "transactions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return an.load_transactions(path)


ROWS = [
    {"signup_time": "2015-01-01 10:00:00", "purchase_time": "2015-01-01 10:00:00",
     "class": 1, "browser": "Chrome", "source": "SEO", "sex": "M", "age": 20,
     "purchase_value": 10.0, "device_id": "D1", "user_id": 1},
    {"signup_time": "2015-01-02 10:00:00", "purchase_time": "2015-01-02 11:00:00",
     "class": 0, "browser": "Chrome", "source": "SEO", "sex": "F", "age": 40,
     "purchase_value": 20.0, "device_id": "D1", "user_id": 2},
]


def test_round_trip_preserves_every_table(tmp_path):
    df = _frame(tmp_path, ROWS)
    path = tmp_path / "snapshot.json"
    snap.save(snap.build(an, df, source_name="test.csv"), path)
    loaded = snap.load(path)

    assert loaded is not None
    assert loaded["source"] == "test.csv"
    assert loaded["overview"]["orders"] == 2
    assert loaded["overview"]["frauds"] == 1
    assert isinstance(loaded["overview"]["first_purchase"], pd.Timestamp)

    live = snap.build_tables(an, df)
    assert set(loaded["tables"]) == set(live)
    for name, table in live.items():
        got = loaded["tables"][name]
        assert list(got.columns) == snap.TABLE_COLUMNS
        assert list(got["group"]) == list(table["group"])
        assert list(got["orders"]) == list(table["orders"])
        assert list(got["frauds"]) == list(table["frauds"])
        assert list(got["fraud_rate"]) == pytest.approx(list(table["fraud_rate"]))
        assert list(got["low_n"]) == list(table["low_n"])


def test_load_returns_none_when_missing(tmp_path):
    assert snap.load(tmp_path / "absent.json") is None


def test_model_block_is_optional(tmp_path):
    df = _frame(tmp_path, ROWS[:1])
    path = tmp_path / "snapshot.json"
    snap.save(snap.build(an, df), path)
    payload = snap.load(path)
    assert payload is not None
    assert payload["model"] == {}
