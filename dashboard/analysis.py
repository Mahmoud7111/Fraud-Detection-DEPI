"""
Historical dashboard aggregations (T4.5).

Owner: Dev E.  Checked by: Dev B (T4.6).

Pandas and NumPy only. Every function takes the transactions DataFrame and
returns a small table with the same columns, so the dashboard and the
numbers Dev B checks come from one place:

    group, orders, frauds, fraud_rate, low_n

These tables are descriptive. They use the whole dataset, so they are NOT
point-in-time features and must not be fed to a model.
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

TARGET = "class"
MIN_ORDERS = 30  # groups smaller than this are flagged (low_n) and drawn lighter

GAP_EDGES = [-np.inf, 1, 3600, 86_400, 7 * 86_400, 30 * 86_400, np.inf]
GAP_LABELS = [
    "≤ 1 second",
    "1 sec – 1 hour",
    "1 hour – 1 day",
    "1 – 7 days",
    "7 – 30 days",
    "> 30 days",
]
AGE_EDGES = [0, 25, 35, 45, 55, 65, np.inf]
AGE_LABELS = ["under 25", "25–34", "35–44", "45–54", "55–64", "65+"]
CPI_EDGES = [-np.inf, 30, 50, 70, np.inf]
CPI_LABELS = ["0–29", "30–49", "50–69", "70+"]
CPI_MISSING = "No CPI score"
DEVICE_EDGES = [0, 1, 2, 5, 10, np.inf]
DEVICE_LABELS = ["1 user", "2 users", "3–5 users", "6–10 users", "11+ users"]
UNKNOWN_COUNTRY = "Unknown (lookup failed)"


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_transactions(path: str | Path) -> pd.DataFrame:
    """Read transactions_clean.csv or transactions_merged.csv and add helper columns."""
    df = pd.read_csv(path, low_memory=False)
    missing = {TARGET, "purchase_time", "signup_time"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    for col in ("signup_time", "purchase_time"):
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

    df["gap_seconds"] = cast(pd.Series, df["purchase_time"] - df["signup_time"]).dt.total_seconds()
    df["purchase_hour"] = cast(pd.Series, df["purchase_time"]).dt.hour.astype("Int64")
    df["purchase_month"] = cast(pd.Series, df["purchase_time"]).dt.strftime("%Y-%m")
    return df


# --------------------------------------------------------------------------
# Core table
# --------------------------------------------------------------------------
def rate_table(df: pd.DataFrame, by: str | pd.Series) -> pd.DataFrame:
    """Orders, frauds and fraud rate per group. Rows with a missing group are dropped."""
    key = cast(pd.Series, df[by]) if isinstance(by, str) else by
    target = cast(pd.Series, df[TARGET])
    out = cast(
        pd.DataFrame,
        target
        .groupby(key, observed=True)
        .agg(orders="size", frauds="sum")
        .reset_index(),
    )
    out.columns = ["group", "orders", "frauds"]
    out["group"] = out["group"].astype(str)
    out["frauds"] = out["frauds"].astype(int)
    out["fraud_rate"] = out["frauds"] / out["orders"]
    out["low_n"] = out["orders"] < MIN_ORDERS
    return cast(pd.DataFrame, out.loc[:, ["group", "orders", "frauds", "fraud_rate", "low_n"]])


def overview(df: pd.DataFrame) -> dict:
    """Headline numbers and data-coverage counts."""
    orders = len(df)
    frauds = int(df[TARGET].sum())
    info = {
        "orders": orders,
        "frauds": frauds,
        "fraud_rate": frauds / orders if orders else float("nan"),
        "first_purchase": df["purchase_time"].min(),
        "last_purchase": df["purchase_time"].max(),
        "bad_timestamps": int(df["purchase_time"].isna().sum() + df["signup_time"].isna().sum()),
        "country_rows": int(cast(pd.Series, df["country"]).notna().sum()) if "country" in df else None,
        "cpi_rows": int(cast(pd.Series, pd.to_numeric(df["cpi_score"], errors="coerce")).notna().sum())
        if "cpi_score" in df
        else None,
    }
    return info


# --------------------------------------------------------------------------
# Tables used by the dashboard
# --------------------------------------------------------------------------
def by_category(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Fraud rate by an existing categorical column (browser, source, sex)."""
    return rate_table(df, column)


def by_age(df: pd.DataFrame) -> pd.DataFrame:
    bands = pd.cut(df["age"], bins=AGE_EDGES, labels=AGE_LABELS, right=False)
    return rate_table(df, pd.Series(bands, name="age_band"))


def by_purchase_value(df: pd.DataFrame, q: int = 8) -> pd.DataFrame:
    """Equal-sized (quantile) purchase-value bands so every band has many orders."""
    bands = pd.Series(pd.qcut(df["purchase_value"], q=q, duplicates="drop"))
    cats = bands.cat.categories
    labels = [f"{iv.left:,.0f}–{iv.right:,.0f}" for iv in cats]
    if len(set(labels)) < len(labels):
        labels = [f"{iv.left:,.2f}–{iv.right:,.2f}" for iv in cats]
    bands = bands.cat.rename_categories(labels)
    return rate_table(df, pd.Series(bands, name="value_band"))


def by_signup_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Time between signup and purchase."""
    bands = pd.cut(df["gap_seconds"], bins=GAP_EDGES, labels=GAP_LABELS)
    return rate_table(df, pd.Series(bands, name="gap_band"))


def by_hour(df: pd.DataFrame) -> pd.DataFrame:
    out = rate_table(df, cast(pd.Series, df["purchase_hour"]).rename("hour"))
    out["group"] = out["group"].str.zfill(2)
    return out


def by_month(df: pd.DataFrame) -> pd.DataFrame:
    return rate_table(df, cast(pd.Series, df["purchase_month"]).rename("month"))


def by_device_sharing(df: pd.DataFrame) -> pd.DataFrame:
    """Fraud rate by how many different users share the order's device (whole dataset)."""
    users_per_device = df.groupby("device_id")["user_id"].transform("nunique")
    bands = pd.cut(users_per_device, bins=DEVICE_EDGES, labels=DEVICE_LABELS)
    return rate_table(df, pd.Series(bands, name="users_on_device"))


# ---- merged-file only ------------------------------------------------------
def by_country(df: pd.DataFrame, top: int = 15, min_orders: int = MIN_ORDERS) -> pd.DataFrame:
    """Top countries by order count, plus one row for orders with no country."""
    country = pd.Series(cast(pd.Series, df["country"]).fillna(UNKNOWN_COUNTRY), name="country")
    t = rate_table(df, country)
    unknown = cast(pd.DataFrame, t.loc[t["group"] == UNKNOWN_COUNTRY])
    known = cast(pd.DataFrame, t.loc[t["group"] != UNKNOWN_COUNTRY])
    known = cast(pd.DataFrame, known.loc[known["orders"] >= min_orders]).nlargest(top, "orders")
    return cast(pd.DataFrame, pd.concat([known, unknown], ignore_index=True))


def _yes_no(series: pd.Series) -> pd.Series:
    mapped = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": "yes", "1": "yes", "false": "no", "0": "no"})
        .fillna("unknown")
    )
    cats = pd.Categorical(mapped, categories=["no", "yes", "unknown"])
    return pd.Series(cats, index=series.index, name=series.name)


def by_flag(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Fraud rate by a true/false IP flag (proxy, hosting); 'unknown' = no lookup result."""
    return rate_table(df, _yes_no(cast(pd.Series, df[column])))


def by_cpi(df: pd.DataFrame) -> pd.DataFrame:
    """Fraud rate by CPI band. Higher CPI score = cleaner country."""
    score = cast(pd.Series, pd.to_numeric(df["cpi_score"], errors="coerce"))
    bands = cast(
        pd.Series,
        pd.cut(score, bins=CPI_EDGES, labels=CPI_LABELS, right=False),
    ).astype(object)
    bands = cast(pd.Series, bands.where(score.notna(), CPI_MISSING))
    cats = pd.Categorical(bands, categories=CPI_LABELS + [CPI_MISSING])
    return rate_table(df, pd.Series(cats, index=df.index, name="cpi_band"))