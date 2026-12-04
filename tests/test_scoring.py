"""
Tests for src/scoring.py (Contract C7) — parity test skeleton (T5.8).
Owner: Dev C   Reviewer: Dev D

Full parity tests require a trained model (models/fraud_pipeline.joblib).
Until the model exists, these tests validate the contract schema and
the error-handling behaviour with a mock pipeline.

Run:
    pytest tests/test_scoring.py
"""
import numpy as np
import pandas as pd
import pytest
from typing import cast
from unittest.mock import MagicMock

import src.scoring as sc
from src.scoring import score_orders

REQUIRED_OUTPUT_COLS = {"order_ref", "risk_score", "rank", "review_flag", "error"}


def _make_orders(n=5):
    """Minimal valid order batch for scoring tests."""
    return pd.DataFrame({
        "order_ref":     [f"ORD-{i:04d}" for i in range(n)],
        "purchase_value": [100.0] * n,
        "age":           [30] * n,
        "hour_of_day":   [14] * n,
        "day_of_week":   [2] * n,
    })


def _mock_pipeline(scores):
    """Return a mock sklearn pipeline that yields given scores."""
    mock = MagicMock()
    iterator = iter(scores)
    mock.predict_proba.side_effect = lambda X: np.array([[1 - s, s] for s in [next(iterator, scores[0])]])
    return mock


class TestScoreOrdersContract:
    def _patch_model(self, scores):
        sc._pipeline = _mock_pipeline(np.array(scores))  # pyright: ignore[reportPrivateUsage]
        sc._threshold = 0.5  # pyright: ignore[reportPrivateUsage]
        sc._spec = {  # pyright: ignore[reportPrivateUsage]
            "purchase_value": "float",
            "age": "float",
            "hour_of_day": "float",
            "day_of_week": "float",
        }

    def test_returns_dataframe(self):
        self._patch_model([0.3, 0.7, 0.4, 0.9, 0.1])
        result = score_orders(_make_orders())
        assert isinstance(result, pd.DataFrame)

    def test_required_columns(self):
        self._patch_model([0.3, 0.7, 0.4, 0.9, 0.1])
        result = score_orders(_make_orders())
        assert REQUIRED_OUTPUT_COLS.issubset(set(result.columns))

    def test_row_count_preserved(self):
        self._patch_model([0.1, 0.2, 0.9, 0.5, 0.6])
        orders = _make_orders(5)
        result = score_orders(orders)
        assert len(result) == 5, "No row must be dropped, even on error."

    def test_risk_score_between_0_and_1(self):
        self._patch_model([0.0, 0.25, 0.5, 0.75, 1.0])
        result = score_orders(_make_orders())
        valid = result["risk_score"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_review_flag_matches_threshold(self):
        self._patch_model([0.3, 0.6, 0.4, 0.8, 0.1])
        result = score_orders(_make_orders())
        # Scores >= 0.5 should be flagged
        assert bool(result["review_flag"][result["risk_score"] >= 0.5].all())
        assert not bool(result["review_flag"][result["risk_score"] < 0.5].any())

    def test_rank_1_has_highest_score(self):
        self._patch_model([0.3, 0.9, 0.5, 0.1, 0.7])
        result = score_orders(_make_orders())
        top = cast(pd.Series, result["risk_score"][result["rank"] == 1]).iloc[0]
        assert top == result["risk_score"].max()


class TestFeatureConstructionGuard:
    """R3: build features from raw fields, or fail loudly — never reindex to NaN."""

    def _patch(self, score=0.6):
        sc._pipeline = _mock_pipeline(np.array([score]))  # pyright: ignore[reportPrivateUsage]
        sc._threshold = 0.5  # pyright: ignore[reportPrivateUsage]
        sc._spec = {  # pyright: ignore[reportPrivateUsage]
            c: "float" for c in sc.MODEL_FEATURE_COLUMNS
        }

    @staticmethod
    def _empty_lookups():
        return dict(
            ip_lookup=pd.DataFrame(),
            country_map=pd.DataFrame(),
            cpi=pd.DataFrame(),
        )

    @staticmethod
    def _raw_orders():
        return pd.DataFrame({
            "order_ref":      ["ORD-1"],
            "user_id":        [101],
            "signup_time":    ["2015-03-01 08:00:00"],
            "purchase_time":  ["2015-03-01 14:30:05"],
            "purchase_value": [34],
            "device_id":      ["DEV-A"],
            "source":         ["SEO"],
            "browser":        ["Chrome"],
            "sex":            ["M"],
            "age":            [30],
            "ip_address":     ["203.0.113.9"],
        })

    def test_raw_orders_are_scored_by_building_features(self):
        self._patch(score=0.6)
        result = score_orders(self._raw_orders(), **self._empty_lookups())
        assert (result["error"] == "").all()
        assert bool(result["risk_score"].notna().all())
        assert result["risk_score"].iloc[0] == pytest.approx(0.6)

    def test_foreign_frame_raises_a_clear_error(self):
        self._patch()
        with pytest.raises(ValueError, match="engineered feature columns"):
            score_orders(pd.DataFrame({"foo": [1, 2]}), **self._empty_lookups())

    def test_partial_features_without_raw_fields_are_errors_not_silent_scores(self):
        # Three feature columns, no identifiers: the old code would reindex the
        # other 16 to NaN and score from imputed constants. It must not.
        self._patch()
        orders = pd.DataFrame({
            "purchase_value": [10.0],
            "age": [30],
            "hour_of_day": [5],
        })
        result = score_orders(orders, **self._empty_lookups())
        assert len(result) == 1
        assert str(result["error"].iloc[0]) != ""
        assert pd.isna(result["risk_score"].iloc[0])
        assert not bool(result["review_flag"].iloc[0])
