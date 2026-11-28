"""
Tests for app/validation.py (task T6.3 — the app input validation helper).
Owner: Dev C   Reviewer: Dev D

The helper mirrors the pipeline's rules; these tests pin the mapping from a
raw merchant upload to the decisions scoring will make.

Run:
    pytest tests/test_app_validation.py
"""
import pandas as pd
import pytest

from app.validation import summarise_validation, validate_headers, validate_rows


def _orders(n=4):
    def cycle(values):
        return (values * ((n // len(values)) + 1))[:n]

    return pd.DataFrame({
        "order_ref":      [f"ORD-{i:04d}" for i in range(n)],
        "user_id":        cycle([101, 102, 103, 104]),
        "signup_time":    ["2015-03-01 08:00:00"] * n,
        "purchase_time":  ["2015-03-01 14:00:00"] * n,
        "purchase_value": cycle([34, 51, 120, 9]),
        "device_id":      cycle(["DEV-A", "DEV-B", "DEV-A", "DEV-C"]),
        "source":         cycle(["SEO", "Ads", "Direct", "Ads"]),
        "browser":        cycle(["Chrome", "FireFox", "IE", "Opera"]),
        "sex":            cycle(["M", "F", "M", "F"]),
        "age":            cycle([30, 41, 25, 60]),
        "ip_address":     cycle(["203.0.113.9", "198.51.100.7", 16777216, "203.0.113.20"]),
    })


def test_clean_rows_collect_no_problems():
    problems = validate_rows(_orders())
    assert problems["problems"].tolist() == ["", "", "", ""]


def test_header_check_reports_missing_columns():
    missing = validate_headers(_orders().drop(columns=["age", "ip_address"]))
    assert missing == ["missing column: age", "missing column: ip_address"]
    assert validate_headers(_orders()) == []


def test_each_problem_class_is_caught():
    orders = _orders(6)
    orders.loc[0, "purchase_time"] = "junk"
    orders.loc[1, "purchase_value"] = 0
    orders.loc[2, "age"] = 150
    orders.loc[3, "sex"] = "X"
    orders.loc[4, "ip_address"] = "1.2.3.999"
    orders.loc[5, "source"] = "TV"
    text = validate_rows(orders)["problems"].tolist()
    assert "purchase_time is missing or unparseable" in text[0]
    assert "purchase_value must be positive" in text[1]
    assert "age outside 18-100" in text[2]
    assert "sex" in text[3] and "vocabulary" in text[3]
    assert "ip_address is not a usable IPv4 address" in text[4]
    assert "source" in text[5] and "vocabulary" in text[5]


def test_purchase_before_signup_is_caught():
    orders = _orders(1)
    orders.loc[0, "signup_time"] = "2015-03-01 20:00:00"
    text = validate_rows(orders)["problems"].tolist()
    assert "purchase_time is before signup_time" in text[0]


def test_raw_spellings_map_into_the_vocabulary():
    # the raw file writes "FireFox" / "IE" / "SEO"; clean.py Title-Cases them
    orders = _orders(1)
    orders.loc[0, "browser"] = "FireFox"
    orders.loc[0, "source"] = "SEO"
    assert validate_rows(orders)["problems"].tolist() == [""]


def test_a_bad_row_does_not_stop_the_rest():
    orders = _orders(3)
    orders.loc[1, "purchase_time"] = ""
    summary = summarise_validation(orders)
    assert summary["rows"] == 3
    assert summary["rows_ready_to_score"] == 2
    assert summary["rows_with_problems"] == 1
    assert summary["header_problems"] == []


def test_header_problems_short_circuit_the_summary():
    orders = _orders(2).drop(columns=["device_id"])
    summary = summarise_validation(orders)
    assert summary["rows_ready_to_score"] == 0
    assert "missing column: device_id" in summary["header_problems"]
