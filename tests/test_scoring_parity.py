"""
Parity and feature-derivation tests for src/scoring.py (T5.8).
Owner: Dev C   Reviewer: Dev D

Two layers:

1. **Contract/derivation tests (always run)** — the raw-order path of
   score_orders() must derive the 19 documented features from merchant fields
   with the same rules as src/features.build_features(), keep error rows, and
   never drop anything. Uses a mock pipeline, like tests/test_scoring.py.

2. **The parity test (T5.8)** — a real sklearn pipeline is trained inside the
   test on synthetic features, and the SAME rows are scored twice:
   offline (features built by build_features, one batch predict) versus
   online (score_orders on raw rows with the earlier rows as history).
   The scores must match to machine precision. This works without
   models/fraud_pipeline.joblib; a second test performs the same check
   against the real saved model when it exists.

Run:
    pytest tests/test_scoring_parity.py
"""
import ipaddress
from typing import cast

import numpy as np
import pandas as pd
import pytest

import src.scoring as sc
from src.scoring import score_orders

FEATURE_COLUMNS = list(sc.MODEL_FEATURE_COLUMNS)

IP_A = int(ipaddress.IPv4Address("203.0.113.9"))
IP_B = int(ipaddress.IPv4Address("198.51.100.7"))


def _mock_pipeline(scores):
    """Mock that yields one score per predict_proba call, like tests/test_scoring.py."""
    from unittest.mock import MagicMock

    mock = MagicMock()
    iterator = iter(scores)
    captured = []

    def side_effect(X):
        captured.append(X.copy())
        score = next(iterator, scores[0])
        return np.array([[1 - score, score]])

    mock.predict_proba.side_effect = side_effect
    mock.captured = captured
    return mock


def _patch(score=0.5, threshold=0.5):
    """Patch the module globals the way tests/test_scoring.py does."""
    mock = _mock_pipeline(np.array([score]))
    sc._pipeline = mock  # pyright: ignore[reportPrivateUsage]
    sc._threshold = threshold  # pyright: ignore[reportPrivateUsage]
    sc._spec = {c: "float" for c in FEATURE_COLUMNS}  # pyright: ignore[reportPrivateUsage]
    return mock


def _raw_orders():
    """Raw merchant-export rows: raw category spellings, dotted IPs, real times."""
    return pd.DataFrame({
        "order_ref":      ["ORD-0001", "ORD-0002", "ORD-0003"],
        "user_id":        [101, 102, 103],
        "signup_time":    ["2015-03-01 08:00:00"] * 3,
        "purchase_time":  ["2015-03-01 14:30:05", "2015-03-02 09:15:00", "2015-03-03 23:45:59"],
        "purchase_value": [34, 51, 120],
        "device_id":      ["DEV-A", "DEV-A", "DEV-B"],
        "source":         ["SEO", "ads", "Direct"],
        "browser":        ["IE", "FireFox", "Chrome"],
        "sex":            ["M", "F", "M"],
        "age":            [30, 41, 25],
        "ip_address":     ["203.0.113.9", "198.51.100.7", "203.0.113.9"],
    })


def _tiny_lookups():
    """A minimal C2/C3 fixture: two known IPs, one country, one CPI row."""
    lookup = pd.DataFrame({
        "ip_int":        [IP_A, IP_B],
        "lookup_status": ["success", "success"],
        "proxy":         [True, False],
        "hosting":       [False, True],
        "country":       ["United States", "United States"],
    })
    name_map = pd.DataFrame({"geo_country": ["United States"], "cpi_country": ["United States"]})
    cpi = pd.DataFrame({"country": ["United States"], "cpi_score": [64.0]})
    return lookup, name_map, cpi


class TestRawFeatureDerivation:
    """The raw path must derive the documented features with clean.py's rules."""

    def test_contract_columns_and_no_drops(self):
        _patch()
        result = self._score()
        assert list(result.columns) == ["order_ref", "risk_score", "rank", "review_flag", "error"]
        assert len(result) == 3 and (result["error"] == "").all()

    def _score(self):
        lookup, name_map, cpi = _tiny_lookups()
        return score_orders(_raw_orders(), ip_lookup=lookup, country_map=name_map, cpi=cpi)

    def test_times_derive_temporal_features(self):
        # 2015-03-01 is a Sunday (day_of_week 6); 14:30:05 is hour 14
        mock = _patch()
        self._score()
        first = mock.captured[0].iloc[0]
        assert first["hour_of_day"] == 14
        assert first["day_of_week"] == 6
        expected_gap = 6 * 3600 + 30 * 60 + 5
        assert first["seconds_since_signup"] == pytest.approx(expected_gap)

    def test_categories_are_standardised_before_encoding(self):
        mock = _patch()
        self._score()
        first, second, third = (frame.iloc[0] for frame in mock.captured)
        assert first["source_seo"] == 1 and first["source_ads"] == 0     # raw "SEO"
        assert second["source_ads"] == 1                                # raw "ads"
        assert third["source_ads"] == 0 and third["source_seo"] == 0    # Direct = reference
        assert first["browser_ie"] == 1                                 # raw "IE" -> Ie
        assert second["browser_firefox"] == 1                           # raw "FireFox"
        assert second["sex_male"] == 0 and first["sex_male"] == 1

    def test_ip_flags_and_cpi_come_from_the_saved_tables(self):
        mock = _patch()
        self._score()
        first = mock.captured[0].iloc[0]
        third = mock.captured[2].iloc[0]
        assert first["ip_lookup_ok"] == 1 and first["is_proxy"] == 1 and first["is_hosting"] == 0
        assert third["ip_lookup_ok"] == 1 and third["is_hosting"] == 0  # reuses the first IP
        assert first["cpi_matched"] == 1 and first["cpi_score"] == 64.0

    def test_users_per_device_counts_within_the_batch(self):
        mock = _patch()
        self._score()
        counts = [frame.iloc[0]["users_per_device"] for frame in mock.captured]
        # ORD-0001 and ORD-0002 share DEV-A with different users; ORD-0003 is new
        assert counts == [1, 2, 1]

    def test_unknown_category_is_an_error_row_and_the_batch_survives(self):
        _patch()
        orders = _raw_orders()
        orders.loc[1, "browser"] = "Edge"
        lookup, name_map, cpi = _tiny_lookups()
        result = score_orders(orders, ip_lookup=lookup, country_map=name_map, cpi=cpi)
        assert len(result) == 3  # never dropped
        err1 = str(result["error"].iloc[1])
        assert err1 != "" and "browser" in err1
        assert pd.isna(result["risk_score"].iloc[1])
        assert not bool(result["review_flag"].iloc[1])
        assert bool((result["error"].take([0, 2]) == "").all())


class TestErrorRows:
    def test_unparseable_time_is_reported_and_kept(self):
        _patch()
        orders = _raw_orders()
        orders.loc[1, "purchase_time"] = "not a date"
        lookup, name_map, cpi = _tiny_lookups()
        result = score_orders(orders, ip_lookup=lookup, country_map=name_map, cpi=cpi)
        assert len(result) == 3
        assert "purchase_time" in str(result["error"].iloc[1])
        assert pd.isna(result["risk_score"].iloc[1]) and not bool(result["review_flag"].iloc[1])
        assert bool((result["rank"].dropna() >= 1).all())

    def test_purchase_before_signup_is_reported(self):
        _patch()
        orders = _raw_orders()
        orders.loc[0, "signup_time"] = "2015-03-01 20:00:00"  # after the purchase
        lookup, name_map, cpi = _tiny_lookups()
        result = score_orders(orders, ip_lookup=lookup, country_map=name_map, cpi=cpi)
        assert "before signup_time" in str(result["error"].iloc[0])


class TestHistoryCounts:
    def test_history_seeds_the_point_in_time_counts(self):
        mock = _patch()
        history = pd.DataFrame({
            "transaction_id": [0],
            "user_id":        [999],
            "signup_time":    pd.to_datetime(["2015-02-01 00:00:00"], utc=True),
            "purchase_time":  pd.to_datetime(["2015-02-01 10:00:00"], utc=True),
            "purchase_value": [20],
            "device_id":      ["DEV-A"],
            "source":         ["Ads"],
            "browser":        ["Chrome"],
            "sex":            ["M"],
            "age":            [33],
            "ip_int":         [123456],
            "ip_lookup_ok":   [1],
            "proxy":          [False],
            "hosting":        [False],
            "cpi_score":      [64.0],
            "cpi_matched":    [1],
            "class":          [0],
            "split":          ["history"],
        })
        lookup, name_map, cpi = _tiny_lookups()
        score_orders(_raw_orders(), history=history, ip_lookup=lookup,
                     country_map=name_map, cpi=cpi)
        first = mock.captured[0].iloc[0]
        # DEV-A already served user 999 before this batch
        assert first["users_per_device"] == 2


class TestParityWithRealPipeline:
    """T5.8: the offline and online paths must give identical scores.

    A real sklearn pipeline is trained in-test; the same rows are scored
    offline (build_features + one batch predict) and online (score_orders on
    raw rows with the earlier rows as history). No saved model is needed.
    """

    def _synthetic_merged(self, n=40):
        from src.common.ips import ip_int_to_str

        base = pd.Timestamp("2015-02-01 00:00:00", tz="UTC")
        rows = []
        for i in range(n):
            signup = base + pd.Timedelta(hours=8 * i)
            purchase = signup + pd.Timedelta(hours=2 + (i % 5))
            ip_int = 16777216 + (i % 7) * 1000
            # proxy/hosting belong to the ADDRESS, not the row (Contract C2),
            # otherwise the deduplicated lookup cannot reproduce them.
            is_proxy = (i % 7) % 5 == 0
            is_hosting = (i % 7) % 3 == 0
            rows.append({
                "transaction_id": i,
                "order_ref":      f"SYN-{i:04d}",
                "user_id":        i,
                "signup_time":    signup,
                "purchase_time":  purchase,
                "purchase_value": float(10 + (i * 7) % 140),
                "device_id":      f"dev_{i % 4}",
                "source":         ["Seo", "Ads", "Direct"][i % 3],
                "browser":        ["Chrome", "Firefox", "Ie", "Safari", "Opera"][i % 5],
                "sex":            "M" if i % 2 else "F",
                "age":            18 + (i % 40),
                "ip_address":     ip_int,               # raw int form, like Fraud_Data.csv
                "ip_str":         ip_int_to_str(ip_int),
                "ip_int":         ip_int,
                "class":          int(i % 9 == 0),
                "split":          "train" if i < n - 10 else "test",
                "lookup_status":  "success",
                "country":        "United States",
                "proxy":          is_proxy,
                "hosting":        is_hosting,
                "ip_lookup_ok":   True,
                "cpi_score":      64.0,
                "cpi_year":       2015,
                "cpi_matched":    True,
            })
        return pd.DataFrame(rows)

    def _real_pipeline(self, feature_frame):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X = feature_frame[FEATURE_COLUMNS].astype(float)
        y = feature_frame["class"].astype(int)
        model = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=500, random_state=42)),
        ])
        model.fit(X, y)
        return model

    def test_online_equals_offline_on_the_same_rows(self):
        from src.features import build_features

        merged = self._synthetic_merged(40)
        offline_features = build_features(merged)
        model = self._real_pipeline(offline_features)

        # offline: one predict over the batch, features built by build_features
        X_offline = offline_features.tail(10)[FEATURE_COLUMNS].astype(float)
        offline_scores = model.predict_proba(X_offline)[:, 1]

        # online: the same rows as RAW orders, with everything earlier as history
        mock = _mock_pipeline(np.array([0.5]))  # real pipeline goes into the globals
        sc._pipeline = model  # pyright: ignore[reportPrivateUsage]
        sc._threshold = 0.5  # pyright: ignore[reportPrivateUsage]
        sc._spec = {c: "float" for c in FEATURE_COLUMNS}  # pyright: ignore[reportPrivateUsage]

        # one row per unique IP, like the real C2 lookup table
        lookup = cast(
            pd.DataFrame,
            merged.loc[:, ["ip_int", "lookup_status", "proxy", "hosting", "country"]]
            .drop_duplicates(subset=["ip_int"])
            .copy(),
        )
        name_map = pd.DataFrame({"geo_country": ["United States"], "cpi_country": ["United States"]})
        cpi = pd.DataFrame({"country": ["United States"], "cpi_score": [64.0]})

        batch = merged.tail(10)[[
            "order_ref", "user_id", "signup_time", "purchase_time", "purchase_value",
            "device_id", "source", "browser", "sex", "age", "ip_address",
        ]].copy()
        batch["signup_time"] = cast(pd.Series, batch["signup_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        batch["purchase_time"] = cast(pd.Series, batch["purchase_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")

        result = score_orders(cast(pd.DataFrame, batch), history=cast(pd.DataFrame, merged.head(30)), ip_lookup=lookup,
                              country_map=name_map, cpi=cpi)
        online_scores = result["risk_score"].to_numpy(dtype=float)
        assert not np.isnan(online_scores).any(), "every scored row must get a score"
        assert bool((result["error"] == "").all()), pd.Series(result["error"][result["error"] != ""]).tolist()
        assert np.allclose(online_scores, offline_scores, atol=1e-12), (
            "parity broken: score_orders() disagrees with the offline pipeline"
        )


class TestParityWithSavedModel:
    """Same parity check against the real saved package, once Dev D saves it."""

    def test_held_out_rows_match_the_saved_pipeline(self):
        from src.config import FEATURES_CSV, MODEL_PIPELINE, TRANSACTIONS_MERGED

        if not MODEL_PIPELINE.exists():
            pytest.skip("models/fraud_pipeline.joblib not saved yet (T5.6)")
        if not (TRANSACTIONS_MERGED.exists() and FEATURES_CSV.exists()):
            pytest.skip("processed data not built yet (run scripts/03 and 04)")

        import joblib

        pipeline = joblib.load(MODEL_PIPELINE)
        merged = pd.read_csv(TRANSACTIONS_MERGED)
        features = pd.read_csv(FEATURES_CSV)

        # load the real package: pipeline, threshold and input_spec from disk
        sc._pipeline = None  # pyright: ignore[reportPrivateUsage] - force a fresh load
        sc._load_model()
        feature_cols = sc._feature_columns()
        if not set(feature_cols).issubset(features.columns):
            pytest.skip("Saved model uses checkout-only inputs; rerun 05_train.py in full mode")

        test_rows = features[features["split"] == "test"]
        offline_scores = pipeline.predict_proba(
            test_rows[feature_cols].astype(float)
        )[:, 1]

        # Align batch to the first 50 test rows in chronological (features.csv) order
        # so history (split != 'test') precedes them and row order matches offline_scores.
        first_50_ids = pd.Series(test_rows["transaction_id"]).head(50).tolist()
        hist_ids = pd.Series(features["transaction_id"][features["split"] != "test"]).tolist()
        history = merged[merged["transaction_id"].isin(hist_ids)]
        batch = (
            merged[merged["transaction_id"].isin(first_50_ids)]
            .set_index("transaction_id")
            .loc[first_50_ids]
            .reset_index()
        )

        result = score_orders(cast(pd.DataFrame, batch), history=cast(pd.DataFrame, history))
        online = result["risk_score"].to_numpy(dtype=float)
        assert not np.isnan(online).any()
        assert np.allclose(online, offline_scores[: len(batch)], atol=1e-9)
