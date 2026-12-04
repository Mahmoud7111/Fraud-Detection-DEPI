"""
Scoring interface (Contract C7) — T5.7.

Owner: Dev C   Reviewer: Dev D

score_orders() is the single entry point for the app. It accepts raw
order fields (the same columns a merchant sees at checkout), builds the
19 point-in-time features with exactly the same code the offline pipeline
uses (src.features.build_features), applies the saved pipeline, and returns
a risk score for every row — including rows that cannot be scored
(error column). No row is ever dropped.

Two input modes, decided per row:

* **pre-enriched** — the row already carries every feature column listed in
  models/input_spec.json (the app may pre-compute them). The values are used
  as given, one predict_proba call per row, in row order.
* **raw order** — otherwise the row is treated as a merchant export row
  (user_id, signup_time, purchase_time, purchase_value, device_id, source,
  browser, sex, age, ip_address). Timestamps are parsed (UTC, like
  src/prep/clean.py), categories are standardised with the same rule
  (strip + Title Case / UPPER) and validated against the documented
  vocabulary, the IP is converted with the canonical rule in
  src/common/ips.py and joined to the saved IP-lookup table (C2), and the
  CPI score is joined through the country-name map (C3). Rows whose lookups
  fail degrade exactly like the offline failures they mirror: flags 0,
  cpi_score NaN, cpi_matched 0.

``users_per_device`` / ``users_per_ip`` are computed with the same
chronological expanding window as offline (src.features._expanding_distinct_users)
by running build_features() itself over ``history`` (earlier transactions in
the merged schema) plus the batch. Without history the batch is its own
history: an unseen device/IP counts 1 — the value the offline definition
gives a first sighting. Because the SAME feature function runs at scoring
time, the parity requirement of T5.8 holds by construction.
"""
from __future__ import annotations

import ipaddress
import json
import logging
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CPI_CSV,
    COUNTRY_MAP_CSV,
    INPUT_SPEC_JSON,
    IP_LOOKUP_CSV,
    MODEL_PIPELINE,
    MODELS_DIR,
    THRESHOLD_JSON,
)
from src.features import (
    BROWSER_LEVELS,
    SEX_LEVELS,
    SOURCE_LEVELS,
    build_features,
)

logger = logging.getLogger(__name__)

_pipeline: Any = None
_threshold: float | None = None
_spec: dict[str, Any] | None = None

# Output column order (Contract C7).
OUTPUT_COLUMNS = ["order_ref", "risk_score", "rank", "review_flag", "error"]

# The 19 model features — mirrors docs/features.md (the single source of truth).
# input_spec.json keys, when the model package exists, take precedence.
MODEL_FEATURE_COLUMNS = [
    "seconds_since_signup", "hour_of_day", "day_of_week",
    "purchase_value", "age", "sex_male",
    "source_ads", "source_seo",
    "browser_chrome", "browser_firefox", "browser_ie", "browser_safari",
    "ip_lookup_ok", "is_proxy", "is_hosting",
    "cpi_score", "cpi_matched",
    "users_per_device", "users_per_ip",
]

# Columns build_features() needs, in the merged-dataset schema (Contract C4).
MERGED_SCHEMA_COLUMNS = [
    "transaction_id", "user_id", "signup_time", "purchase_time",
    "purchase_value", "device_id", "source", "browser", "sex", "age",
    "ip_int", "ip_lookup_ok", "proxy", "hosting", "cpi_score", "cpi_matched",
    "class", "split",
]

# Raw merchant fields accepted by the raw-order path (the app's upload schema).
# A batch that has neither these nor the full engineered feature set is a
# programming error, not a bad row, so it is rejected loudly.
RAW_ORDER_INPUTS = [
    "user_id", "signup_time", "purchase_time", "purchase_value", "device_id",
    "source", "browser", "sex", "age", "ip_address",
]


def _load_model():
    """Lazy-load the pipeline and threshold from disk."""
    global _pipeline, _threshold, _spec
    if _pipeline is None:
        _pipeline = joblib.load(MODEL_PIPELINE)
        _threshold = json.loads(THRESHOLD_JSON.read_text())["threshold"]
        _spec = json.loads(INPUT_SPEC_JSON.read_text())
        logger.info("Model loaded. Threshold=%.4f", _threshold)


def _feature_columns() -> list[str]:
    """The model's feature columns: input_spec.json keys when present, else the documented 19."""
    if _spec:
        return list(_spec.keys())
    return list(MODEL_FEATURE_COLUMNS)


def _parse_ip_value(value):
    """Accept the raw float/int form or a dotted string; None when unusable."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.count(".") == 3:
            try:
                return int(ipaddress.IPv4Address(text))
            except (ipaddress.AddressValueError, ValueError):
                return None
        try:
            return int(float(text))
        except (TypeError, ValueError):
            return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _standardise_category(value, column: str) -> str | None:
    """Apply the clean.py rule (strip + Title Case / UPPER); None when unknown."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if column == "sex":
        text = text.upper()
        return text if text in SEX_LEVELS else None
    text = text.title()
    allowed = SOURCE_LEVELS if column == "source" else BROWSER_LEVELS
    return text if text in allowed else None


def _to_flag_float(series: pd.Series) -> pd.Series:
    """Normalise a proxy/hosting-style column to Float64 flags (1.0 / 0.0 / NaN).

    The saved CSVs store True/False as text with empty cells for failures.
    build_features() runs ``pd.to_numeric(...).fillna(0)`` on these columns,
    which rejects the nullable *boolean* dtype ("Invalid value '0' for dtype
    'boolean'"), so scoring hands them over as plain floats instead.
    """
    if series.dtype == bool:
        return series.astype("float")
    text = series.astype("string").str.strip().str.lower()
    return pd.Series(text.map({"true": 1.0, "false": 0.0}), index=series.index, dtype="Float64")


def _lookup_file(pipeline_path) -> Any:
    """The pipeline lookup file when it exists, else the bundled copy in models/.

    ``data/interim/`` is git-ignored, so a deployed checkout only has the slim
    gzipped copies written by ``scripts/09_package_deploy.py``. Local runs keep
    using the full pipeline files, so nothing changes offline.
    """
    if pipeline_path.exists():
        return pipeline_path
    bundled = MODELS_DIR / f"{pipeline_path.name}.gz"
    return bundled if bundled.exists() else pipeline_path


def _load_lookups() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The saved C2/C3 tables, or empty frames when they are not bundled yet."""
    ip_lookup_path = _lookup_file(IP_LOOKUP_CSV)
    cpi_path = _lookup_file(CPI_CSV)
    country_map_path = _lookup_file(COUNTRY_MAP_CSV)

    lookup = pd.DataFrame(columns=pd.Index(["ip_int", "lookup_status", "proxy", "hosting"]))
    if ip_lookup_path.exists():
        table = pd.read_csv(ip_lookup_path, low_memory=False)
        if {"ip_int", "lookup_status", "proxy", "hosting"} <= set(table.columns):
            keep_cols = ["ip_int", "lookup_status", "proxy", "hosting"]
            if "country" in table.columns:
                keep_cols.append("country")
            lookup = cast(pd.DataFrame, table.loc[:, keep_cols].copy())
            lookup["proxy"] = _to_flag_float(pd.Series(lookup["proxy"]))
            lookup["hosting"] = _to_flag_float(pd.Series(lookup["hosting"]))
    name_map = pd.DataFrame(columns=pd.Index(["geo_country", "cpi_country"]))
    cpi = pd.DataFrame(columns=pd.Index(["country", "cpi_score"]))
    if country_map_path.exists() and cpi_path.exists():
        mapping = pd.read_csv(country_map_path, dtype=str)
        if {"geo_country", "cpi_country"} <= set(mapping.columns):
            name_map = cast(pd.DataFrame, mapping.loc[:, ["geo_country", "cpi_country"]].copy())
        table = pd.read_csv(cpi_path)
        if {"country", "cpi_score"} <= set(table.columns):
            cpi = cast(pd.DataFrame, table.loc[:, ["country", "cpi_score"]].copy())
    return cast(pd.DataFrame, lookup), cast(pd.DataFrame, name_map), cast(pd.DataFrame, cpi)


def _lookup_country_for(lookup: pd.DataFrame, ip_int: pd.Series) -> pd.Series:
    """The API's country name per IP (empty where unknown) — needed for the CPI chain."""
    if not len(lookup) or "country" not in lookup.columns:
        return pd.Series([""] * len(ip_int), index=ip_int.index, dtype="string")
    table = lookup[["ip_int", "country"]].copy()
    ip_values = cast(pd.Series, pd.to_numeric(cast(pd.Series, table["ip_int"]), errors="coerce"))
    table["ip_int"] = ip_values.astype("Int64")
    joined = pd.DataFrame({"ip_int": ip_int}).merge(
        table, on="ip_int", how="left", validate="many_to_one"
    )
    return pd.Series(joined["country"].fillna(""), index=ip_int.index, dtype="string")


def _enrich_rows(
    rows: pd.DataFrame,
    lookup: pd.DataFrame,
    name_map: pd.DataFrame,
    cpi: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Turn raw order rows into the merged-schema frame build_features() expects.

    Returns the enriched frame plus one problem message per row (empty when
    the row is fine). Row order is preserved; problem rows are excluded from
    the returned frame and reported to the caller.
    """
    frame = pd.DataFrame(index=range(len(rows)))
    problems: list[str] = [""] * len(rows)

    frame["user_id"] = pd.to_numeric(
        rows["user_id"] if "user_id" in rows.columns else pd.Series(np.nan, index=rows.index),
        errors="coerce",
    )
    frame["purchase_value"] = pd.to_numeric(
        rows["purchase_value"] if "purchase_value" in rows.columns else pd.Series(np.nan, index=rows.index),
        errors="coerce",
    )
    age_series = pd.to_numeric(
        rows["age"] if "age" in rows.columns else pd.Series(np.nan, index=rows.index),
        errors="coerce",
    )
    frame["age"] = pd.Series(age_series, index=rows.index).clip(lower=18, upper=100)
    frame["device_id"] = rows["device_id"] if "device_id" in rows.columns else pd.NA

    signup = pd.Series(
        pd.to_datetime(
            rows["signup_time"] if "signup_time" in rows.columns else pd.Series(pd.NaT, index=rows.index),
            utc=True,
            errors="coerce",
        ),
        index=rows.index,
    )
    purchase = pd.Series(
        pd.to_datetime(
            rows["purchase_time"] if "purchase_time" in rows.columns else pd.Series(pd.NaT, index=rows.index),
            utc=True,
            errors="coerce",
        ),
        index=rows.index,
    )
    frame["signup_time"] = signup
    frame["purchase_time"] = purchase

    for index in range(len(rows)):
        messages = []
        if pd.isna(purchase.iloc[index]):
            messages.append("purchase_time is missing or unparseable")
        if pd.isna(signup.iloc[index]):
            messages.append("signup_time is missing or unparseable")
        elif not pd.isna(purchase.iloc[index]) and purchase.iloc[index] < signup.iloc[index]:
            messages.append("purchase_time is before signup_time")
        if pd.isna(frame["purchase_value"].iloc[index]):
            messages.append("purchase_value is missing or not numeric")
        if pd.isna(frame["age"].iloc[index]):
            messages.append("age is missing or not numeric")
        if "device_id" in rows and pd.isna(frame["device_id"].iloc[index]):
            messages.append("device_id is missing")
        if pd.isna(frame["user_id"].iloc[index]):
            messages.append("user_id is missing or not numeric")
        problems[index] = "; ".join(messages)

    # Categories: same standardisation as clean.py, then the vocabulary guard.
    for column in ("source", "browser", "sex"):
        raw_values = (
            rows[column]
            if column in rows.columns
            else pd.Series([None] * len(rows), index=rows.index)
        )
        mapped = [_standardise_category(value, column) for value in raw_values]
        frame[column] = pd.Series(mapped, index=frame.index, dtype="object")
        for index, standard in enumerate(mapped):
            if standard is None and not problems[index]:
                problems[index] = (
                    f"{column} value {raw_values.iloc[index]!r} is outside the cleaned "
                    "vocabulary — see docs/features.md"
                )

    # IP → canonical integer (the C2 rule) → saved lookup flags.
    ip_values = (
        rows["ip_address"]
        if "ip_address" in rows.columns
        else pd.Series([None] * len(rows), index=rows.index)
    )
    ip_int = [_parse_ip_value(value) for value in ip_values]
    for index, parsed in enumerate(ip_int):
        if parsed is None and not problems[index]:
            problems[index] = "ip_address is not a usable IPv4 address"
    frame["ip_int"] = pd.array(
        [v if v is not None else pd.NA for v in ip_int], dtype="Int64"
    )
    frame["ip_lookup_ok"] = False
    if len(lookup):
        table = lookup[["ip_int", "lookup_status", "proxy", "hosting"]].copy()
        ip_values = cast(
            pd.Series, pd.to_numeric(cast(pd.Series, table["ip_int"]), errors="coerce")
        )
        table["ip_int"] = ip_values.astype("Int64")
        # proxy/hosting come only from the lookup side: drop any empty
        # placeholders so the join cannot create _x/_y duplicates.
        placeholders = [c for c in ("proxy", "hosting") if c in frame.columns]
        joined = frame.drop(columns=placeholders).merge(
            table, on="ip_int", how="left", validate="many_to_one"
        )
        frame["ip_lookup_ok"] = (joined["lookup_status"] == "success").fillna(False).to_numpy()
        frame["proxy"] = joined["proxy"].to_numpy(dtype="float64", na_value=np.nan)
        frame["hosting"] = joined["hosting"].to_numpy(dtype="float64", na_value=np.nan)
    else:
        frame["proxy"] = np.full(len(frame), np.nan)
        frame["hosting"] = np.full(len(frame), np.nan)

    # Country → CPI (the C3 chain). Unmatched stays NaN / 0, like offline.
    frame["ip_lookup_country"] = _lookup_country_for(lookup, pd.Series(frame["ip_int"])).to_numpy()
    placeholders = [c for c in ("cpi_score", "cpi_matched") if c in frame.columns]
    left = frame.drop(columns=placeholders)
    frame["cpi_score"] = np.nan
    frame["cpi_matched"] = False
    if len(name_map) and len(cpi):
        mapped = left.merge(
            name_map, left_on="ip_lookup_country", right_on="geo_country",
            how="left", validate="many_to_one",
        )
        scored = mapped.merge(
            cpi, left_on="cpi_country", right_on="country",
            how="left", validate="many_to_one",
        )
        frame["cpi_score"] = scored["cpi_score"].to_numpy()
        frame["cpi_matched"] = (
            scored["cpi_score"].notna()
            & scored["cpi_country"].notna()
            & (scored["cpi_country"] != "")
        ).to_numpy()
    return frame, problems


def _prepare_history(history: pd.DataFrame | None) -> pd.DataFrame:
    """Normalise the optional history frame to the merged schema (may be empty).

    Accepts data/processed/transactions_merged.csv as loaded from disk: the
    boolean/flag columns that a CSV round-trip stores as text are restored,
    timestamps are parsed, and class/split defaults are provided.
    """
    if history is None or len(history) == 0:
        return pd.DataFrame(columns=pd.Index(MERGED_SCHEMA_COLUMNS))

    frame = history.copy()
    frame["purchase_time"] = pd.to_datetime(frame["purchase_time"], utc=True, errors="coerce")
    frame["signup_time"] = pd.to_datetime(frame["signup_time"], utc=True, errors="coerce")
    for column in ("proxy", "hosting"):
        if column in frame:
            frame[column] = _to_flag_float(pd.Series(frame[column]))
    for column in ("ip_lookup_ok", "cpi_matched"):
        if column in frame:
            values = frame[column]
            if values.dtype == bool:
                frame[column] = values.astype(int)
            else:
                frame[column] = (
                    values.astype("string").str.strip().str.lower()
                    .map({"true": 1, "false": 0}).fillna(0).astype(int)
                )
    for column in ("user_id", "purchase_value", "age", "ip_int", "cpi_score"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "class" not in frame:
        frame["class"] = 0
    if "split" not in frame:
        frame["split"] = "history"
    missing = [c for c in MERGED_SCHEMA_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            "history is missing merged-schema columns: " + ", ".join(missing)
            + " — pass data/processed/transactions_merged.csv"
        )
    return cast(pd.DataFrame, frame.loc[:, MERGED_SCHEMA_COLUMNS])


def score_orders(
    orders: pd.DataFrame,
    history: pd.DataFrame | None = None,
    ip_lookup: pd.DataFrame | None = None,
    country_map: pd.DataFrame | None = None,
    cpi: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score a batch of raw orders.

    Parameters
    ----------
    orders : pd.DataFrame
        Each row is one order. Either a raw merchant export (the fields listed
        in the module docstring) or a pre-enriched row that already carries
        every feature column from models/input_spec.json.
    history : pd.DataFrame, optional
        Earlier transactions in the merged schema (e.g.
        data/processed/transactions_merged.csv), so the point-in-time counts
        (users_per_device / users_per_ip) match the offline pipeline exactly.
        Without it the batch is its own history (first sighting = 1).
    ip_lookup, country_map, cpi : pd.DataFrame, optional
        Overrides for the saved C2/C3 tables (tests, or fresher merchant data).

    Returns
    -------
    pd.DataFrame
        Columns: order_ref, risk_score (0–1), rank (1 = highest risk),
        review_flag (bool), error (str, empty on success).
        A row that cannot be scored is returned with risk_score=NaN,
        review_flag=False, and an error message — it is never dropped.
    """
    _load_model()
    assert _pipeline is not None and _threshold is not None
    feature_cols = _feature_columns()

    if ip_lookup is not None or country_map is not None or cpi is not None:
        saved_lookup, saved_map, saved_cpi = _load_lookups()
        lookup = ip_lookup if ip_lookup is not None else saved_lookup
        name_map = country_map if country_map is not None else saved_map
        cpi_table = cpi if cpi is not None else saved_cpi
    else:
        lookup, name_map, cpi_table = _load_lookups()

    if "order_ref" in orders.columns:
        refs = orders["order_ref"].astype(str).reset_index(drop=True)
    else:
        refs = pd.Series([f"row-{i}" for i in range(len(orders))], dtype="string")

    n = len(orders)
    risk = pd.Series(np.nan, index=range(n), dtype=float)
    problems = [""] * n

    fast_mask = np.zeros(n, dtype=bool)   # rows that already carry the features
    has_all_feature_cols = all(column in orders.columns for column in feature_cols)
    if n and not has_all_feature_cols:
        # Neither a complete feature table nor raw merchant fields: nothing can
        # be built, and guessing (reindex -> NaN) would return a confident
        # number from imputed constants. Reject the batch instead.
        if not (set(orders.columns) & set(RAW_ORDER_INPUTS)):
            raise ValueError(
                "score_orders() needs either all engineered feature columns "
                f"({', '.join(feature_cols)}) or raw order fields "
                f"({', '.join(RAW_ORDER_INPUTS)}). "
                f"Received columns: {', '.join(map(str, orders.columns))}"
            )
    if has_all_feature_cols:
        for position in range(n):
            row = orders.iloc[position]
            # cpi_score is legitimately NaN for ~15% of rows; the pipeline imputes/handles it.
            if all(column == "cpi_score" or pd.notna(row[column]) for column in feature_cols):
                fast_mask[position] = True

    # ── fast path: one predict per row, in row order ──────────────────────────
    for position in np.flatnonzero(fast_mask):
        row = orders.iloc[position][feature_cols]
        X = pd.DataFrame([row.to_numpy()], columns=pd.Index(feature_cols)).astype(float)
        try:
            risk.iloc[position] = float(_pipeline.predict_proba(X)[0, 1])
        except Exception as exc:
            problems[position] = f"scoring failed: {exc}"
            logger.warning("predict failed for %s: %s", refs.iloc[position], exc)

    # ── raw path: enrich, build features with the offline code, predict ──────
    slow_positions = np.flatnonzero(~fast_mask)
    if len(slow_positions):
        raw_rows = orders.iloc[slow_positions].reset_index(drop=True)
        enriched, sub_problems = _enrich_rows(raw_rows, lookup, name_map, cpi_table)
        for local, problem in enumerate(sub_problems):
            if problem:
                problems[int(slow_positions[local])] = problem

        ok_local = [i for i, problem in enumerate(sub_problems) if not problem]
        if ok_local:
            good = enriched.iloc[ok_local].reset_index(drop=True)
            hist = _prepare_history(history)
            good["transaction_id"] = np.arange(len(hist), len(hist) + len(good))
            good["class"] = 0
            good["split"] = "score"
            good = good[MERGED_SCHEMA_COLUMNS]
            if len(hist):
                combined = pd.concat(
                    [hist.dropna(axis=1, how="all"), good.dropna(axis=1, how="all")],
                    ignore_index=True,
                ).reindex(columns=MERGED_SCHEMA_COLUMNS)
            else:
                combined = good
            try:
                features = build_features(combined)
            except Exception as exc:
                for local in ok_local:
                    problems[int(slow_positions[local])] = f"feature building failed: {exc}"
                features = None
            if features is not None:
                # build_features() must produce every column the model expects.
                # Never let a reindex turn a missing engineered column into NaN.
                missing = [c for c in feature_cols if c not in features.columns]
                if missing:
                    message = "feature building did not produce: " + ", ".join(missing)
                    for local in ok_local:
                        problems[int(slow_positions[local])] = message
                    features = None
            if features is not None:
                batch_features = features.tail(len(good)).reset_index(drop=True)
                values = batch_features.reindex(columns=feature_cols)
                for local in range(len(good)):
                    X = values.iloc[[local]]
                    try:
                        risk.iloc[int(slow_positions[ok_local[local]])] = float(
                            _pipeline.predict_proba(X)[0, 1]
                        )
                    except Exception as exc:
                        problems[int(slow_positions[ok_local[local]])] = f"scoring failed: {exc}"

    result = pd.DataFrame({
        "order_ref": refs,
        "risk_score": risk,
        "error": pd.Series(problems, dtype="string"),
    })
    result["review_flag"] = (result["risk_score"] >= _threshold).fillna(False)
    # Rank: 1 = highest risk (NaN rows get the lowest rank, ties share a rank).
    result["rank"] = (
        result["risk_score"].rank(ascending=False, method="min", na_option="bottom").astype("Int64")
    )
    return cast(pd.DataFrame, result.loc[:, OUTPUT_COLUMNS].reset_index(drop=True))
