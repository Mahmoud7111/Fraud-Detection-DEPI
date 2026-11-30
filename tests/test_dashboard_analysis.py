"""Tests for dashboard/analysis.py (T4.5).

Every table is checked against counts worked out by hand on a tiny dataset,
so a wrong group, a wrong bin or a wrong rate shows up here before Dev B's check (T4.6).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard import analysis as an


def _write_csv(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "transactions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row(signup: str, purchase: str, label: int, **extra) -> dict:
    return {"signup_time": signup, "purchase_time": purchase, "class": label, **extra}


# ---- loading ----------------------------------------------------------------
def test_load_adds_gap_hour_and_month(tmp_path):
    path = _write_csv(
        tmp_path,
        [
            _row("2015-01-01 10:00:00", "2015-01-01 10:00:30", 1),
            _row("2015-01-02 08:00:00", "2015-01-02 14:00:00", 0),
        ],
    )
    df = an.load_transactions(path)
    assert list(df["gap_seconds"]) == [30.0, 6 * 3600.0]
    assert list(df["purchase_hour"]) == [10, 14]
    assert list(df["purchase_month"]) == ["2015-01", "2015-01"]


def test_load_rejects_file_without_target(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"signup_time": ["2015-01-01"], "purchase_time": ["2015-01-01"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        an.load_transactions(path)


# ---- core table -------------------------------------------------------------
def test_rate_table_counts_orders_frauds_and_rate():
    df = pd.DataFrame({"browser": ["Chrome", "Chrome", "Chrome", "IE", "IE"], "class": [1, 0, 1, 0, 0]})
    table = an.rate_table(df, "browser").set_index("group")
    assert table.loc["Chrome", "orders"] == 3
    assert table.loc["Chrome", "frauds"] == 2
    assert table.loc["Chrome", "fraud_rate"] == pytest.approx(2 / 3)
    assert table.loc["IE", "frauds"] == 0
    assert table.loc["IE", "fraud_rate"] == 0.0


def test_small_groups_are_flagged_low_n():
    df = pd.DataFrame({"browser": ["Chrome"] * 3, "class": [1, 0, 0]})
    table = an.rate_table(df, "browser")
    assert bool(table.loc[0, "low_n"]) is True  # 3 < MIN_ORDERS (30)


def test_overview_headline_numbers(tmp_path):
    path = _write_csv(
        tmp_path,
        [
            _row("2015-01-01 10:00:00", "2015-01-01 10:00:30", 1),
            _row("2015-01-01 10:00:00", "2015-01-03 10:00:30", 0),
            _row("2015-01-01 10:00:00", "2015-01-05 10:00:30", 1),
            _row("2015-01-01 10:00:00", "2015-01-07 10:00:30", 0),
        ],
    )
    info = an.overview(an.load_transactions(path))
    assert info["orders"] == 4
    assert info["frauds"] == 2
    assert info["fraud_rate"] == 0.5
    assert info["bad_timestamps"] == 0
    assert info["country_rows"] is None  # clean file has no country column
    assert info["cpi_rows"] is None


# ---- bins ---------------------------------------------------------------------
def test_age_bands_use_left_closed_edges():
    df = pd.DataFrame({"age": [24, 25, 34, 35], "class": [1, 0, 0, 1]})
    table = an.by_age(df).set_index("group")
    assert table.loc["under 25", "orders"] == 1
    assert table.loc["25–34", "orders"] == 2  # 25 and 34 both fall here
    assert table.loc["35–44", "orders"] == 1
    assert "65+" not in table.index  # empty bands are not drawn


def test_signup_gap_bands(tmp_path):
    path = _write_csv(
        tmp_path,
        [
            _row("2015-01-01 10:00:00", "2015-01-01 10:00:00", 1),  # 0 s
            _row("2015-01-01 10:00:00", "2015-01-01 10:00:30", 1),  # 30 s
            _row("2015-01-01 10:00:00", "2015-01-01 12:00:00", 0),  # 2 h
        ],
    )
    table = an.by_signup_gap(an.load_transactions(path)).set_index("group")
    assert table.loc["≤ 1 second", "frauds"] == 1
    assert table.loc["1 sec – 1 hour", "orders"] == 1
    assert table.loc["1 hour – 1 day", "orders"] == 1


def test_device_sharing_counts_distinct_users_per_device():
    df = pd.DataFrame(
        {
            "device_id": ["d1", "d1", "d2"],
            "user_id": [1, 2, 3],
            "class": [1, 0, 0],
        }
    )
    table = an.by_device_sharing(df).set_index("group")
    assert table.loc["2 users", "orders"] == 2  # both orders on d1
    assert table.loc["2 users", "frauds"] == 1
    assert table.loc["1 user", "orders"] == 1  # d2 has one user


def test_hour_labels_are_two_digits(tmp_path):
    path = _write_csv(
        tmp_path,
        [
            _row("2015-01-01 08:00:00", "2015-01-01 09:00:00", 0),
            _row("2015-01-01 08:00:00", "2015-01-01 14:00:00", 1),
        ],
    )
    table = an.by_hour(an.load_transactions(path))
    assert list(table["group"]) == ["09", "14"]


# ---- flags, CPI, country ------------------------------------------------------
def test_flag_maps_true_false_and_missing_to_yes_no_unknown():
    df = pd.DataFrame({"is_proxy": [True, False, None], "class": [1, 0, 0]})
    table = an.by_flag(df, "is_proxy").set_index("group")
    assert table.loc["yes", "frauds"] == 1
    assert table.loc["no", "orders"] == 1
    assert table.loc["unknown", "orders"] == 1


def test_cpi_bands_and_missing_label():
    df = pd.DataFrame({"cpi_score": [35.0, 75.0, np.nan], "class": [1, 0, 0]})
    table = an.by_cpi(df).set_index("group")
    assert table.loc["30–49", "frauds"] == 1
    assert table.loc["70+", "orders"] == 1
    assert table.loc[an.CPI_MISSING, "orders"] == 1


def test_country_drops_small_countries_but_keeps_unknown(monkeypatch):
    df = pd.DataFrame(
        {
            "country": ["US", "US", "US", "EG", None],
            "class": [1, 0, 0, 0, 1],
        }
    )
    table = an.by_country(df, min_orders=2).set_index("group")
    assert "EG" not in table.index  # only 1 order, below min_orders
    assert table.loc["US", "orders"] == 3
    assert table.loc[an.UNKNOWN_COUNTRY, "frauds"] == 1