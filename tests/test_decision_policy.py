"""
Tests for src/decision_policy.py (two-track product rule).
Owner: Dev A   Reviewer: Dev C

Run:
    pytest tests/test_decision_policy.py
"""
import numpy as np
import pandas as pd
import pytest

from src.decision_policy import DECISIONS, assign_decisions, summarise_decisions


class TestAssignDecisions:
    def test_known_device_above_threshold_is_review(self):
        out = assign_decisions([3], [0.9], threshold=0.5)
        assert out.iloc[0] == "review"

    def test_known_device_below_threshold_is_auto_approve(self):
        out = assign_decisions([2], [0.1], threshold=0.5)
        assert out.iloc[0] == "auto_approve"

    def test_new_device_is_step_up_without_cutoff(self):
        out = assign_decisions([1, 1], [0.9, 0.01], threshold=0.5)
        assert out.tolist() == ["step_up", "step_up"]

    def test_new_device_cutoff_splits_the_cohort(self):
        out = assign_decisions(
            [1, 1], [0.9, 0.9], threshold=0.5,
            purchase_value=[100.0, 10.0], step_up_min_value=50.0,
        )
        assert out.tolist() == ["step_up", "approve_new_device"]

    def test_unscorable_known_row_is_not_auto_approved(self):
        out = assign_decisions([4], [np.nan], threshold=0.5)
        assert out.iloc[0] == "review"

    def test_mixed_cohort(self):
        out = assign_decisions(
            [1, 1, 5, 5], [0.1, 0.1, 0.9, 0.1], threshold=0.5
        )
        assert out.tolist() == ["step_up", "step_up", "review", "auto_approve"]

    def test_preserves_row_order_and_name(self):
        out = assign_decisions([1, 5, 1], [0.0, 0.9, 0.0], threshold=0.5)
        assert out.name == "decision"
        assert out.tolist() == ["step_up", "review", "step_up"]

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            assign_decisions([1, 2], [0.5], threshold=0.5)

    def test_cutoff_without_value_raises(self):
        with pytest.raises(ValueError):
            assign_decisions([1], [0.5], threshold=0.5, step_up_min_value=10.0)

    def test_all_decisions_are_documented(self):
        out = assign_decisions(
            [1, 1, 3, 3], [0.1, 0.1, 0.9, 0.1], threshold=0.5,
            purchase_value=[100.0, 10.0, 100.0, 10.0], step_up_min_value=50.0,
        )
        assert set(out).issubset(set(DECISIONS))


class TestSummariseDecisions:
    def test_counts_and_shares(self):
        decisions = ["review", "review", "step_up", "auto_approve"]
        y = [1, 0, 1, 0]
        table = summarise_decisions(decisions, y)
        assert table.loc["review", "n"] == 2
        assert table.loc["review", "frauds"] == 1
        assert table.loc["review", "fraud_rate"] == pytest.approx(0.5)
        assert table.loc["step_up", "share_of_frauds"] == pytest.approx(0.5)

    def test_without_labels_has_no_fraud_columns(self):
        table = summarise_decisions(["review", "step_up"])
        assert "frauds" not in table.columns
        assert table.loc["review", "n"] == 1

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            summarise_decisions(["review", "step_up"], [0])


def test_decisions_are_strings_not_pandas_na():
    out = assign_decisions(pd.Series([1]), pd.Series([0.0]), threshold=0.5)
    assert out.notna().all()
    assert out.dtype == object
