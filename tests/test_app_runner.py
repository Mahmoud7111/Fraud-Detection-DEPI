"""
Tests for app/runner.py (task T6.3): validate-then-score behaviour of the app.

These run on the committed sample batch and never need a trained model:
the scorer is replaced where a model result is needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import runner


@pytest.fixture()
def batch() -> pd.DataFrame:
    """The sample batch without any row that blocks scoring.

    The demo file may contain deliberately bad rows. These tests build their own
    bad rows, so they start from rows that are known to be valid.
    """
    raw = runner.read_orders(runner.SAMPLE_BATCH)
    problems = runner.describe_problems(raw)
    blocked = (problems.loc[problems["blocks_scoring"], "row"] - 1).to_list()
    clean = raw.drop(index=blocked).reset_index(drop=True)
    assert len(clean) >= 3, "the sample batch needs at least 3 valid rows"
    return clean


# ---- reading ---------------------------------------------------------------
def test_read_orders_strips_header_whitespace():
    data = b"order_ref , user_id\nA,1\n"
    assert list(runner.read_orders(data).columns) == ["order_ref", "user_id"]


def test_order_ref_is_created_when_absent_and_filled_when_blank(batch):
    no_ref = runner.ensure_order_ref(batch.drop(columns=["order_ref"]))
    assert list(no_ref["order_ref"][:2]) == ["ROW-0001", "ROW-0002"]

    blank = batch.copy()
    blank.loc[1, "order_ref"] = "  "
    assert runner.ensure_order_ref(blank).loc[1, "order_ref"] == "ROW-0002"


# ---- placeholder mode (no model) ------------------------------------------
def test_placeholder_scores_keep_every_row_and_disable_ranking(batch):
    results, info = runner.run_scoring(batch, use_model=False)
    assert len(results) == len(batch)
    assert info["mode"] == "placeholder"
    assert bool((results["risk_score"] == runner.PLACEHOLDER_SCORE).all())
    assert bool(results["rank"].isna().all())
    assert not bool(results["review_flag"].any())
    assert set(results["order_ref"]) == set(batch["order_ref"])


def test_result_columns_follow_contract_c7(batch):
    results, _ = runner.run_scoring(batch, use_model=False)
    assert list(results.columns[:5]) == ["order_ref", "risk_score", "rank", "review_flag", "error"]


def test_demo_label_is_carried_as_actual_class_only_when_present(batch):
    with_label, _ = runner.run_scoring(batch, use_model=False)
    assert "actual_class" in with_label.columns
    without, _ = runner.run_scoring(batch.drop(columns=["class"]), use_model=False)
    assert "actual_class" not in without.columns


# ---- bad rows are kept, not dropped ---------------------------------------
def test_blocked_row_stays_with_error_and_no_score(batch):
    bad = batch.copy()
    bad["purchase_value"] = bad["purchase_value"].astype(object)
    bad.loc[0, "purchase_value"] = "abc"
    results, info = runner.run_scoring(bad, use_model=False)
    row = results[results["order_ref"] == bad.loc[0, "order_ref"]].iloc[0]
    assert len(results) == len(batch)
    assert "purchase_value" in row["error"]
    assert np.isnan(row["risk_score"])
    assert info["scored"] == len(batch) - 1
    assert info["with_errors"] == 1


def test_missing_required_column_blocks_every_row(batch):
    results, info = runner.run_scoring(batch.drop(columns=["ip_address"]), use_model=False)
    assert len(results) == len(batch)
    assert bool(results["risk_score"].isna().all())
    assert results["error"].str.contains("missing column: ip_address").all()
    assert info["scored"] == 0


def test_age_outside_range_is_a_warning_not_a_blocker(batch):
    young = batch.copy()
    young.loc[0, "age"] = 17
    problems = runner.describe_problems(young)
    assert (problems["row"] == 1).any()  # the age warning is reported
    assert not bool(problems["blocks_scoring"].any())
    results, _ = runner.run_scoring(young, use_model=False)
    assert bool(results["risk_score"].notna().all())


def test_describe_problems_numbers_rows_from_one(batch):
    bad = batch.copy()
    bad.loc[2, "sex"] = "X"
    problems = runner.describe_problems(bad)
    third = problems[problems["row"] == 3]
    assert len(third) == 1 and third.iloc[0]["blocks_scoring"]


# ---- model path (scorer replaced) -----------------------------------------
def _fake_scorer(orders: pd.DataFrame) -> pd.DataFrame:
    scores = np.linspace(0.1, 0.9, len(orders))
    return pd.DataFrame(
        {
            "order_ref": orders["order_ref"].to_numpy(),
            "risk_score": scores,
            "rank": range(len(orders), 0, -1),
            "review_flag": scores >= 0.8,
            "error": [""] * len(orders),
        }
    )


def test_model_results_are_ranked_and_sorted_highest_risk_first(batch, monkeypatch):
    monkeypatch.setattr("src.scoring.score_orders", _fake_scorer)
    results, info = runner.run_scoring(batch, use_model=True)
    assert info["mode"] == "model"
    assert len(results) == len(batch)
    assert results["rank"].iloc[0] == 1
    assert results["risk_score"].is_monotonic_decreasing
    assert results["review_flag"].sum() == info["flagged"] > 0


def test_blocked_rows_are_not_sent_to_the_scorer(batch, monkeypatch):
    seen = {}

    def spy(orders):
        seen["n"] = len(orders)
        seen["has_class"] = "class" in orders.columns
        return _fake_scorer(orders)

    monkeypatch.setattr("src.scoring.score_orders", spy)
    bad = batch.copy()
    bad.loc[0, "sex"] = "X"
    results, _ = runner.run_scoring(bad, use_model=True)
    assert seen["n"] == len(batch) - 1
    assert not seen["has_class"]  # the label never reaches the model
    assert len(results) == len(batch)


def test_model_failure_is_reported_and_never_replaced_by_placeholder(batch, monkeypatch):
    def boom(orders):
        raise RuntimeError("model file is corrupt")

    monkeypatch.setattr("src.scoring.score_orders", boom)
    results, info = runner.run_scoring(batch, use_model=True)
    assert len(results) == len(batch)
    assert bool(results["risk_score"].isna().all())
    assert bool(results["error"].str.contains("model file is corrupt").all())
    assert "could not score" in info["note"]


def test_scorer_returning_wrong_row_count_is_an_error_not_a_misalignment(batch, monkeypatch):
    monkeypatch.setattr("src.scoring.score_orders", lambda orders: _fake_scorer(orders).iloc[:-1])
    results, _ = runner.run_scoring(batch, use_model=True)
    assert bool(results["risk_score"].isna().all())
    assert bool(results["error"].str.contains("scorer returned").all())


def test_default_mode_follows_whether_the_model_file_exists(batch, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "MODEL_FILE", tmp_path / "missing.joblib")
    assert not runner.model_available()
    _, info = runner.run_scoring(batch)
    assert info["mode"] == "placeholder"
