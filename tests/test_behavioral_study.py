"""Unit tests for the Stage 1–3 non-destructive improvement study.

Verifies point-in-time boundaries (no future leakage), rolling window
edges, review-budget metrics, and XGBoost candidate generation.
"""
from __future__ import annotations

import datetime
import importlib

import numpy as np
import pandas as pd

from src.modeling.experiments.xgboost_exp import xgboost_available, xgboost_candidates

study = importlib.import_module("scripts.07_reliable_improvement_study")


def _make_merged(rows: list[tuple[int, str, int, int, int, str]]) -> pd.DataFrame:
    """rows = (tx_id, device_id, ip_int, offset_sec, age, sex)."""
    base = datetime.datetime(2015, 3, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    records = []
    for tx_id, dev, ip_int, offset_sec, age, sex in rows:
        purchase = base + datetime.timedelta(seconds=offset_sec)
        records.append(
            {
                "transaction_id": tx_id,
                "user_id": 1000 + tx_id,
                "signup_time": purchase - datetime.timedelta(hours=2),
                "purchase_time": purchase,
                "purchase_value": 40.0,
                "device_id": dev,
                "age": age,
                "sex": sex,
                "ip_int": ip_int,
            }
        )
    return pd.DataFrame(records)


def test_rolling_windows_and_no_future_leakage():
    # Same device d1 at t=0, t=1800 (30m), t=3600 (1h exact), t=3601 (1h+1s after t=0)
    rows = [
        (0, "d1", 100_000, 0, 30, "M"),
        (1, "d1", 100_000, 1800, 30, "M"),
        (2, "d1", 200_000, 3600, 35, "F"),
        (3, "d1", 200_000, 3601, 35, "F"),
    ]
    df_full = _make_merged(rows)
    out_full = study.build_candidate_behavioral_features(df_full)

    # First sighting vs subsequent
    assert out_full["device_first_seen"].tolist() == [1, 0, 0, 0]
    assert np.isnan(out_full["seconds_since_prev_device_tx"].iloc[0])
    assert out_full["seconds_since_prev_device_tx"].iloc[1:].tolist() == [1800.0, 1800.0, 1.0]

    # 1h rolling window:
    # t=0: 0 prior
    # t=1800: sees t=0 -> 1
    # t=3600: sees t=0, t=1800 -> 2
    # t=3601: t=0 is 3601s old (outside 3600s), sees t=1800, t=3600 -> 2
    assert out_full["device_tx_last_1h"].tolist() == [0, 1, 2, 2]
    assert out_full["device_tx_last_24h"].tolist() == [0, 1, 2, 3]

    # Persona & IP change detection
    assert out_full["same_persona_prev_device"].tolist() == [0, 1, 0, 1]
    assert out_full["device_ip_changed"].tolist() == [0, 0, 1, 0]

    # Truncating future rows must leave earlier rows identical
    out_prefix = study.build_candidate_behavioral_features(df_full.iloc[:2].copy())
    pd.testing.assert_frame_equal(out_prefix, out_full.iloc[:2])

    # Shuffling input rows must produce identical per-row features when re-aligned
    shuffled = df_full.iloc[[3, 1, 0, 2]].copy()
    out_shuf = study.build_candidate_behavioral_features(shuffled).loc[df_full.index]
    pd.testing.assert_frame_equal(out_shuf, out_full)


def test_evaluate_at_budgets():
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0] * 10)  # 100 rows, 20 positives
    y_score = np.linspace(1.0, 0.0, 100)
    # First 20 rows (top 20%) have highest scores: positions 0,2,10,12 -> in top 10 (10%) there are 2 positives
    m = study.evaluate_at_budgets(y_true, y_score)
    assert m["n"] == 100
    assert m["positives"] == 20
    assert m["tp@10pct"] == 2
    assert m["p@10pct"] == 0.2
    assert m["r@10pct"] == 0.1
    assert m["top_50"] == 10
    assert m["top_100"] == 20


def test_xgboost_candidates_safe_whether_installed_or_not():
    cands = list(xgboost_candidates())
    if xgboost_available():
        assert len(cands) > 0
    else:
        assert cands == []
