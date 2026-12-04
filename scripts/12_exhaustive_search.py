"""
Script: 12_exhaustive_search.py
Task: Test_new exploration — search for a better model without changing contracts.

What it tries (all on the same 19 frozen features unless stated):
  1. HGB hyperparameter grid
  2. HGB monotonic constraints on users_per_device / users_per_ip
  3. HGB class-weight variants
  4. XGBoost grid
  5. Random Forest / ExtraTrees
  6. Logistic Regression
  7. Feature subsets + point-in-time interactions
  8. Time-decay sample weights (recent rows matter more)
  9. Separate new-device / shared-device models
 10. IsolationForest anomaly score as an extra feature
 11. Rank/probability ensembles of the best base models

Model selection uses VALIDATION only. Test is reported for the top candidates so
we can see whether a validation gain survives. Nothing overwrites models/,
features.csv, or any contract.

Run from the project root:

    python scripts/12_exhaustive_search.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import FEATURES_CSV, RANDOM_SEED, TRANSACTIONS_MERGED
from src.evaluation import evaluate
from src.modeling.pipeline import NON_FEATURE_COLUMNS, build_preprocessor

XGBClassifier: Any = None
try:
    from xgboost import XGBClassifier as _XGBClassifier
    XGBClassifier = _XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    XGBClassifier = None
    HAS_XGB = False

ID_COLS = {"purchase_time"}
BASE_FEATURES = None  # filled in main


def top_metrics(y_true, scores, share):
    k = int(np.ceil(len(scores) * share))
    order = np.argsort(-scores, kind="stable")[:k]
    caught = int(np.asarray(y_true)[order].sum())
    return k, caught, caught / k


def fit_and_score(
    name: str,
    family: str,
    features: str,
    model,
    X_train: pd.DataFrame,
    y_train,
    X_valid: pd.DataFrame,
    y_valid,
    X_test: pd.DataFrame,
    y_test,
    scaler: str | None = None,
    sample_weight=None,
) -> dict:
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(scaler=scaler, feature_cols=list(X_train.columns))),
        ("clf", model),
    ])
    if sample_weight is None:
        pipe.fit(X_train, y_train)
    else:
        pipe.fit(X_train, y_train, clf__sample_weight=sample_weight)

    valid_scores = pipe.predict_proba(X_valid)[:, 1]
    test_scores = pipe.predict_proba(X_test)[:, 1]
    v = evaluate(y_valid, valid_scores)
    t = evaluate(y_test, test_scores)
    _, v1, v1p = top_metrics(y_valid, valid_scores, 0.01)
    _, v5, v5p = top_metrics(y_valid, valid_scores, 0.05)
    _, t1, t1p = top_metrics(y_test, test_scores, 0.01)
    _, t5, t5p = top_metrics(y_test, test_scores, 0.05)

    return {
        "name": name,
        "family": family,
        "features": features,
        "valid_pr_auc": v["pr_auc"],
        "valid_roc_auc": v["roc_auc"],
        "valid_top1_%": 100 * v1p,
        "valid_top5_%": 100 * v5p,
        "test_pr_auc": t["pr_auc"],
        "test_roc_auc": t["roc_auc"],
        "test_top1_%": 100 * t1p,
        "test_top5_%": 100 * t5p,
        "valid_scores": valid_scores,
        "test_scores": test_scores,
        "n_features": X_train.shape[1],
    }


def hgb(**kw):
    model = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    return model.set_params(**kw)


def add_interactions(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    upd = out["users_per_device"].astype(float)
    upi = out["users_per_ip"].astype(float)
    out["upd_x_upi"] = upd * upi
    out["upd_ratio"] = upd / (upi + 1.0)
    out["log_upd"] = np.log1p(upd)
    out["log_upi"] = np.log1p(upi)
    out["new_device"] = (upd == 1).astype(int)
    out["value_per_user"] = out["purchase_value"].astype(float) / (upd + 1.0)
    out["signup_log"] = np.log1p(out["seconds_since_signup"].clip(lower=0))
    out["hour_sin"] = np.sin(2 * np.pi * out["hour_of_day"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour_of_day"] / 24.0)
    out["is_night"] = ((out["hour_of_day"] < 6) | (out["hour_of_day"] >= 22)).astype(int)
    return out


def main() -> None:
    global BASE_FEATURES
    df = pd.read_csv(FEATURES_CSV)
    meta = pd.read_csv(
        TRANSACTIONS_MERGED,
        usecols=lambda column: column in {"transaction_id", "purchase_time"},
    ).drop_duplicates("transaction_id")
    df = df.merge(meta, on="transaction_id", how="left")

    BASE_FEATURES = [c for c in df.columns if c not in NON_FEATURE_COLUMNS | ID_COLS]
    train = df[df["split"] == "train"].copy()
    valid = df[df["split"] == "valid"].copy()
    test = df[df["split"] == "test"].copy()

    y_train, y_valid, y_test = train["class"], valid["class"], test["class"]
    X_train, X_valid, X_test = (
        cast(pd.DataFrame, train.loc[:, BASE_FEATURES]),
        cast(pd.DataFrame, valid.loc[:, BASE_FEATURES]),
        cast(pd.DataFrame, test.loc[:, BASE_FEATURES]),
    )
    print(f"rows: train={len(train):,} valid={len(valid):,} test={len(test):,} | features={len(BASE_FEATURES)}")

    results: list[dict] = []

    def record(**kwargs):
        row = fit_and_score(**kwargs)
        results.append(row)
        print(
            f"{row['family']:12s} {row['name']:42s} feat={row['features']:14s} "
            f"valid={row['valid_pr_auc']:.4f} test={row['test_pr_auc']:.4f} "
            f"v_top1={row['valid_top1_%']:.1f}% v_top5={row['valid_top5_%']:.1f}%"
        )
        return row

    # 0. Baseline
    record(name="hgb_champion", family="hgb", features="base19", model=hgb(),
           X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid,
           X_test=X_test, y_test=y_test)

    # 1. HGB grid
    grid = [
        dict(max_iter=500, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50),
        dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20),
        dict(max_iter=800, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=20),
        dict(max_iter=250, learning_rate=0.10, max_leaf_nodes=15, min_samples_leaf=50),
        dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=100),
        dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20),
        dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=100),
        dict(max_iter=250, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=50),
        dict(max_iter=500, learning_rate=0.10, max_leaf_nodes=15, min_samples_leaf=20),
        dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=0.0),
        dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=10.0),
        dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20),
    ]
    for i, params in enumerate(grid):
        record(name=f"hgb_grid_{i}", family="hgb", features="base19", model=hgb(**params),
               X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid,
               X_test=X_test, y_test=y_test)

    # 2. Monotonic constraints: more users on a device/IP cannot lower risk.
    monotonic = [0] * len(BASE_FEATURES)
    for col in ("users_per_device", "users_per_ip"):
        monotonic[BASE_FEATURES.index(col)] = 1
    try:
        record(name="hgb_monotonic_counts", family="hgb", features="base19",
               model=hgb(monotonic_cst=monotonic),
               X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid,
               X_test=X_test, y_test=y_test)
    except Exception as exc:  # older sklearn without monotonic_cst
        print("monotonic constraint skipped:", exc)

    # 3. Class-weight variants
    for w in (5, 10, 21):
        record(name=f"hgb_cw_{w}", family="hgb", features="base19",
               model=hgb(class_weight={0: 1, 1: w}),
               X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid,
               X_test=X_test, y_test=y_test)

    # 4. XGBoost grid
    if HAS_XGB:
        xgb_grid = [
            (4, 50, 21), (4, 10, 21), (4, 50, 1), (5, 50, 21),
            (3, 50, 21), (4, 50, 10), (5, 10, 21), (3, 10, 1),
        ]
        for depth, mcw, spw in xgb_grid:
            record(
                name=f"xgb_d{depth}_mcw{mcw}_spw{spw}", family="xgboost", features="base19",
                model=XGBClassifier(
                    n_estimators=300, learning_rate=0.05, max_depth=depth,
                    min_child_weight=mcw, subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=spw, reg_lambda=1.0, tree_method="hist",
                    eval_metric="aucpr", n_jobs=-1, random_state=RANDOM_SEED,
                ),
                X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid,
                X_test=X_test, y_test=y_test,
            )

    # 5. Random Forest / ExtraTrees
    for depth, leaf in ((8, 50), (12, 50), (12, 20), (None, 50), (8, 20)):
        record(name=f"rf_d{depth}_leaf{leaf}", family="random_forest", features="base19",
               model=RandomForestClassifier(
                   n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                   class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_SEED,
               ),
               X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid,
               X_test=X_test, y_test=y_test)
    for depth, leaf in ((12, 50), (None, 50), (12, 20)):
        record(name=f"et_d{depth}_leaf{leaf}", family="extra_trees", features="base19",
               model=ExtraTreesClassifier(
                   n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                   class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_SEED,
               ),
               X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid,
               X_test=X_test, y_test=y_test)

    # 6. Logistic Regression
    for C in (0.01, 0.1, 1.0):
        record(name=f"logreg_C{C}", family="logreg", features="base19",
               model=LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                                        random_state=RANDOM_SEED),
               X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid,
               X_test=X_test, y_test=y_test, scaler="robust")

    # 7. Feature subsets and interactions
    X_train_i, X_valid_i, X_test_i = (add_interactions(x) for x in (X_train, X_valid, X_test))
    record(name="hgb_interactions", family="hgb", features="base19+interactions",
           model=hgb(), X_train=X_train_i, y_train=y_train, X_valid=X_valid_i,
           y_valid=y_valid, X_test=X_test_i, y_test=y_test)

    counts_plus = [
        "users_per_device", "users_per_ip", "seconds_since_signup",
        "purchase_value", "age", "hour_of_day", "day_of_week", "sex_male",
    ]
    counts_plus = [c for c in counts_plus if c in BASE_FEATURES]
    record(name="hgb_counts_plus", family="hgb", features="counts_plus",
           model=hgb(), X_train=X_train[counts_plus], y_train=y_train,
           X_valid=X_valid[counts_plus], y_valid=y_valid,
           X_test=X_test[counts_plus], y_test=y_test)

    weak = ["cpi_score", "cpi_matched", "is_proxy", "is_hosting", "ip_lookup_ok"]
    no_weak = [c for c in BASE_FEATURES if c not in weak]
    record(name="hgb_no_weak", family="hgb", features="no_weak",
           model=hgb(), X_train=X_train[no_weak], y_train=y_train,
           X_valid=X_valid[no_weak], y_valid=y_valid,
           X_test=X_test[no_weak], y_test=y_test)

    counts_only = ["users_per_device", "users_per_ip", "seconds_since_signup", "purchase_value", "age"]
    record(name="hgb_counts_only", family="hgb", features="counts_only",
           model=hgb(), X_train=X_train[counts_only], y_train=y_train,
           X_valid=X_valid[counts_only], y_valid=y_valid,
           X_test=X_test[counts_only], y_test=y_test)

    # 8. Time-decay sample weights (recent training rows matter more)
    times = cast(pd.Series, pd.to_datetime(train["purchase_time"], utc=True, errors="coerce"))
    age_days = (times.max() - times).dt.total_seconds().to_numpy() / 86400.0
    age_days = np.nan_to_num(age_days, nan=0.0)
    for half_life in (30, 90, 180):
        weights = np.clip(0.5 ** (age_days / half_life), 0.01, 1.0)
        record(name=f"hgb_time_decay_{half_life}d", family="hgb", features="base19",
               model=hgb(), X_train=X_train, y_train=y_train,
               X_valid=X_valid, y_valid=y_valid, X_test=X_test, y_test=y_test,
               sample_weight=weights)

    # 9. Separate new-device / shared-device models
    def regime_scores(model_new, model_shared):
        new_tr = cast(pd.Series, X_train["users_per_device"]).eq(1).to_numpy()
        new_va = cast(pd.Series, X_valid["users_per_device"]).eq(1).to_numpy()
        new_te = cast(pd.Series, X_test["users_per_device"]).eq(1).to_numpy()
        scores = {}
        for tag, mask, X, y in (
            ("valid", new_va, X_valid, y_valid),
            ("test", new_te, X_test, y_test),
        ):
            out = np.empty(len(X))
            pipe_new = Pipeline([("pre", build_preprocessor(scaler=None, feature_cols=list(X.columns))),
                                 ("clf", model_new)])
            pipe_new.fit(X_train[new_tr], y_train[new_tr])
            out[mask] = pipe_new.predict_proba(X[mask])[:, 1]
            pipe_shared = Pipeline([("pre", build_preprocessor(scaler=None, feature_cols=list(X.columns))),
                                    ("clf", model_shared)])
            pipe_shared.fit(X_train[~new_tr], y_train[~new_tr])
            out[~mask] = pipe_shared.predict_proba(X[~mask])[:, 1]
            scores[tag] = out
        return scores

    reg = regime_scores(hgb(), hgb())
    for tag, y in (("valid", y_valid), ("test", y_test)):
        m = evaluate(y, reg[tag])
        k1, c1, p1 = top_metrics(y, reg[tag], 0.01)
        k5, c5, p5 = top_metrics(y, reg[tag], 0.05)
        results.append({
            "name": "hgb_regime", "family": "regime", "features": "base19",
            "valid_pr_auc": m["pr_auc"] if tag == "valid" else np.nan,
            "valid_roc_auc": m["roc_auc"] if tag == "valid" else np.nan,
            "valid_top1_%": 100 * p1 if tag == "valid" else np.nan,
            "valid_top5_%": 100 * p5 if tag == "valid" else np.nan,
            "test_pr_auc": m["pr_auc"] if tag == "test" else np.nan,
            "test_roc_auc": m["roc_auc"] if tag == "test" else np.nan,
            "test_top1_%": 100 * p1 if tag == "test" else np.nan,
            "test_top5_%": 100 * p5 if tag == "test" else np.nan,
            "valid_scores": reg["valid"] if tag == "valid" else None,
            "test_scores": reg["test"] if tag == "test" else None,
            "n_features": len(BASE_FEATURES),
        })
    # merge the two regime rows into one for display
    rows = [r for r in results if r["name"] == "hgb_regime"]
    merged = rows[0].copy()
    merged.update({k: v for k, v in rows[1].items() if k.startswith("test_") or k == "test_scores"})
    results = [r for r in results if r["name"] != "hgb_regime"] + [merged]
    print(f"{'regime':12s} {'hgb_regime':42s} feat={'base19':14s} "
          f"valid={merged['valid_pr_auc']:.4f} test={merged['test_pr_auc']:.4f} "
          f"v_top1={merged['valid_top1_%']:.1f}% v_top5={merged['valid_top5_%']:.1f}%")

    # 10. IsolationForest anomaly score as an extra feature
    imputer = SimpleImputer(strategy="median").fit(X_train)
    iso = IsolationForest(n_estimators=100, max_samples=cast(Any, 256), contamination="auto",
                          n_jobs=-1, random_state=RANDOM_SEED).fit(imputer.transform(X_train[y_train == 0]))
    def with_iso(X):
        out = X.copy()
        out["iso_score"] = -iso.score_samples(imputer.transform(X))
        return out
    record(name="hgb_iso_feature", family="hgb", features="base19+iso",
           model=hgb(), X_train=with_iso(X_train), y_train=y_train,
           X_valid=with_iso(X_valid), y_valid=y_valid,
           X_test=with_iso(X_test), y_test=y_test)

    # 11. Ensembles of the best base19 model per family
    base = [r for r in results if r["features"] == "base19" and r["valid_scores"] is not None]
    best = {}
    for r in sorted(base, key=lambda x: x["valid_pr_auc"], reverse=True):
        best.setdefault(r["family"], r)
    chosen = list(best.values())
    print("ensemble members:", [(r["family"], r["name"], round(r["valid_pr_auc"], 4)) for r in chosen])

    def add_ensemble(label, score_fn):
        assert BASE_FEATURES is not None
        v = score_fn([r["valid_scores"] for r in chosen])
        t = score_fn([r["test_scores"] for r in chosen])
        vm, tm = evaluate(y_valid, v), evaluate(y_test, t)
        _, _, v1p = top_metrics(y_valid, v, 0.01)
        _, _, v5p = top_metrics(y_valid, v, 0.05)
        _, _, t1p = top_metrics(y_test, t, 0.01)
        _, _, t5p = top_metrics(y_test, t, 0.05)
        row = {
            "name": label, "family": "ensemble", "features": "base19",
            "valid_pr_auc": vm["pr_auc"], "valid_roc_auc": vm["roc_auc"],
            "valid_top1_%": 100 * v1p, "valid_top5_%": 100 * v5p,
            "test_pr_auc": tm["pr_auc"], "test_roc_auc": tm["roc_auc"],
            "test_top1_%": 100 * t1p, "test_top5_%": 100 * t5p,
            "valid_scores": v, "test_scores": t, "n_features": len(BASE_FEATURES),
        }
        results.append(row)
        print(f"{'ensemble':12s} {label:42s} feat={'base19':14s} "
              f"valid={row['valid_pr_auc']:.4f} test={row['test_pr_auc']:.4f} "
              f"v_top1={row['valid_top1_%']:.1f}% v_top5={row['valid_top5_%']:.1f}%")

    add_ensemble("rank_mean", lambda ss: np.mean([rankdata(s) / len(s) for s in ss], axis=0))
    add_ensemble("prob_mean", lambda ss: np.mean(ss, axis=0))

    # Report
    frame = pd.DataFrame([{k: v for k, v in r.items() if not k.endswith("_scores")} for r in results])
    frame = frame.sort_values("valid_pr_auc", ascending=False)
    out = FEATURES_CSV.parent / "exhaustive_search.csv"
    frame.to_csv(out, index=False)

    print("\n\n## Top 20 by validation PR-AUC\n")
    cols = ["family", "name", "features", "valid_pr_auc", "test_pr_auc",
            "valid_top1_%", "valid_top5_%", "test_top1_%", "test_top5_%"]
    display = frame[cols].head(20).copy()
    for c in display.columns:
        if display[c].dtype.kind == "f":
            display[c] = display[c].round(4)
    print(display.to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
