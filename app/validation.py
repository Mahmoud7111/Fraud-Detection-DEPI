"""
Input validation for the Stage A app (task T6.3, validation helper).

Owner: Dev C   Reviewer: Dev D

The app calls these functions BEFORE scoring so a bad upload gets clear,
row-level messages in the preview step instead of silent surprises.
Validation is deliberately separate from scoring: ``score_orders()`` never
raises on bad rows, this module tells the user what is wrong with them.

The rules mirror the pipeline exactly:

* timestamps parse as UTC and ``purchase_time >= signup_time`` (clean.py step 1-2);
* ``age`` within 18-100 (clean.py step 3 clips, so out-of-range is a warning);
* ``source`` / ``browser`` / ``sex`` must map into the documented vocabulary
  (features.py SOURCE_LEVELS / BROWSER_LEVELS / SEX_LEVELS) after the same
  Title Case / UPPER standardisation;
* ``ip_address`` must be a usable IPv4 in float, integer or dotted form
  (the canonical conversion in src/common/ips.py);
* ``purchase_value`` is a positive number.
"""
from __future__ import annotations

import ipaddress
from typing import cast

import pandas as pd

from src.features import BROWSER_LEVELS, SEX_LEVELS, SOURCE_LEVELS

REQUIRED_ORDER_COLUMNS = [
    "user_id", "signup_time", "purchase_time", "purchase_value", "device_id",
    "source", "browser", "sex", "age", "ip_address",
]

AGE_MIN, AGE_MAX = 18, 100


def _standardise(value, column: str) -> str | None:
    """The clean.py standardisation; None when the value leaves the vocabulary."""
    text = str(value).strip()
    if column == "sex":
        text = text.upper()
        return text if text in SEX_LEVELS else None
    text = text.title()
    allowed = SOURCE_LEVELS if column == "source" else BROWSER_LEVELS
    return text if text in allowed else None


def _parse_ip(value) -> bool:
    """True when the value converts to a usable IPv4 (float, int or dotted)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return False
        if text.count(".") == 3:
            try:
                ipaddress.IPv4Address(text)
                return True
            except (ipaddress.AddressValueError, ValueError):
                return False
        try:
            return int(float(text)) >= 0
        except (TypeError, ValueError):
            return False
    try:
        return int(float(value)) >= 0
    except (TypeError, ValueError):
        return False


def validate_headers(orders: pd.DataFrame) -> list[str]:
    """Missing required columns; an empty list means the upload can proceed."""
    missing = [column for column in REQUIRED_ORDER_COLUMNS if column not in orders.columns]
    return [f"missing column: {column}" for column in missing]


def validate_rows(orders: pd.DataFrame) -> pd.DataFrame:
    """One row per input row with a ``problems`` string (empty when fine).

    Every check is independent, so one row can collect several problems.
    A missing optional column is reported once per affected row, never as an
    exception, so the preview can still show the rest.
    """
    problems: list[str] = [""] * len(orders)

    def add(index: int, message: str) -> None:
        problems[index] = (problems[index] + "; " + message) if problems[index] else message

    signup_raw = (
        orders["signup_time"]
        if "signup_time" in orders
        else pd.Series([None] * len(orders), index=orders.index)
    )
    purchase_raw = (
        orders["purchase_time"]
        if "purchase_time" in orders
        else pd.Series([None] * len(orders), index=orders.index)
    )
    signup = cast(pd.Series, pd.to_datetime(signup_raw, format="mixed", utc=True, errors="coerce"))
    purchase = cast(pd.Series, pd.to_datetime(purchase_raw, format="mixed", utc=True, errors="coerce"))

    for index in range(len(orders)):
        if pd.isna(purchase.iloc[index]):
            add(index, "purchase_time is missing or unparseable (YYYY-MM-DD HH:MM:SS)")
        if pd.isna(signup.iloc[index]):
            add(index, "signup_time is missing or unparseable (YYYY-MM-DD HH:MM:SS)")
        elif not pd.isna(purchase.iloc[index]) and purchase.iloc[index] < signup.iloc[index]:
            add(index, "purchase_time is before signup_time")

        if "purchase_value" in orders:
            value = cast(
                float,
                pd.to_numeric(orders["purchase_value"].iloc[index], errors="coerce"),
            )
            if pd.isna(value):
                add(index, "purchase_value is missing or not numeric")
            elif value <= 0:
                add(index, "purchase_value must be positive")
        else:
            add(index, "purchase_value column is missing")

        if "age" in orders:
            age = cast(float, pd.to_numeric(orders["age"].iloc[index], errors="coerce"))
            if pd.isna(age):
                add(index, "age is missing or not numeric")
            elif not AGE_MIN <= age <= AGE_MAX:
                add(index, f"age outside {AGE_MIN}-{AGE_MAX} (the pipeline clips it)")
        else:
            add(index, "age column is missing")

        for column in ("source", "browser", "sex"):
            if column not in orders:
                add(index, f"{column} column is missing")
            elif pd.isna(orders[column].iloc[index]):
                add(index, f"{column} is empty")
            elif _standardise(orders[column].iloc[index], column) is None:
                allowed = {"source": SOURCE_LEVELS, "browser": BROWSER_LEVELS, "sex": SEX_LEVELS}[column]
                add(index, f"{column} {orders[column].iloc[index]!r} is outside the vocabulary {allowed}")

        if "ip_address" not in orders or not _parse_ip(orders["ip_address"].iloc[index]):
            add(index, "ip_address is not a usable IPv4 address (float, integer or dotted)")

        if "device_id" not in orders or pd.isna(orders["device_id"].iloc[index]) or str(orders["device_id"].iloc[index]).strip() == "":
            add(index, "device_id is missing (needed for the users_per_device feature)")
        if "user_id" not in orders or pd.isna(orders["user_id"].iloc[index]):
            add(index, "user_id is missing (needed for the point-in-time counts)")

    return pd.DataFrame({"row": range(len(orders)), "problems": problems})


def summarise_validation(orders: pd.DataFrame) -> dict:
    """The preview summary the app shows: rows, problems, ready-to-score count."""
    header_problems = validate_headers(orders)
    if header_problems:
        return {
            "rows": len(orders),
            "rows_with_problems": len(orders),
            "rows_ready_to_score": 0,
            "header_problems": header_problems,
        }
    problems = validate_rows(orders)
    bad = len(problems[problems["problems"] != ""])
    return {
        "rows": len(orders),
        "rows_with_problems": bad,
        "rows_ready_to_score": len(orders) - bad,
        "header_problems": [],
    }
