"""
Script: 14_ip_cpi_diagnostics.py
Purpose: Test the hypothesis that the low new-device PR-AUC is caused by a broken
IP / CPI merge. Read-only: nothing is overwritten.

What it checks:
  1. Coverage of the ip-api lookup and the CPI join.
  2. ip-api country vs the static Kaggle IpAddress_to_Country.csv (Contract C2 input),
     before and after country-name aliases.
  3. Whether the raw ip_address values look like real traffic or uniform random
     integers (first-octet distribution, public-unicast share).
  4. Whether country identity or CPI carries any fraud signal in the test
     new-device cohort (chi-square, CPI quintiles, univariate AUC).
  5. Ablation: full 19 features vs internal 14 (no IP/CPI) vs external 5 only,
     including a 5-seed check of full vs internal.

Run from the project root:

    python scripts/14_ip_cpi_diagnostics.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import (
    COUNTRY_MAP_CSV,
    CPI_CSV,
    DATA_RAW,
    FEATURES_CSV,
    IP_COUNTRY_FILE,
    IP_LOOKUP_CSV,
    TRANSACTIONS_MERGED,
)
from src.modeling.pipeline import NON_FEATURE_COLUMNS, build_preprocessor

EXTERNAL = ["ip_lookup_ok", "is_proxy", "is_hosting", "cpi_score", "cpi_matched"]

# Spelling variants between ip-api and the static Kaggle range file.
ALIASES = {
    "south korea": "korea republic of",
    "the netherlands": "netherlands",
    "russia": "russian federation",
    "taiwan": "taiwan; republic of china (roc)",
    "vietnam": "viet nam",
    "czechia": "czech republic",
    "turkiye": "turkey",
    "macao": "macau",
    "congo republic": "republic of the congo",
    "cape verde": "cabo verde",
    "united states of america": "united states",
}


def static_country(ip: np.ndarray, table: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    """Map integer IPs to the static range file's country; returns (country, covered)."""
    table = table.sort_values("lower_bound_ip_address")
    lows = table["lower_bound_ip_address"].to_numpy(dtype=np.int64)
    highs = table["upper_bound_ip_address"].to_numpy(dtype=np.int64)
    names = table["country"].to_numpy()
    idx = np.searchsorted(lows, ip, side="right") - 1
    covered = idx >= 0
    safe = np.where(covered, idx, 0)
    covered &= ip <= highs[safe]
    return pd.Series(names[safe], dtype=object).where(covered, None), covered


def load() -> pd.DataFrame:
    feats = pd.read_csv(FEATURES_CSV)
    merged = pd.read_csv(
        TRANSACTIONS_MERGED,
        usecols=lambda column: column in {
            "transaction_id", "ip_int", "ip_address", "lookup_status", "country",
            "proxy", "hosting", "cpi_year", "purchase_time",
        },
    ).rename(columns={"lookup_status": "api_status"})
    return feats.merge(merged, on="transaction_id", how="left")


def coverage(df: pd.DataFrame) -> None:
    print("== 1. coverage ==")
    print(f"rows                       {len(df):,}")
    print(f"ip-api success             {df['api_status'].eq('success').mean():.2%}")
    print(f"country present if success {df.loc[df.api_status.eq('success'), 'country'].notna().mean():.2%}")
    print(f"CPI matched (all rows)     {df['cpi_matched'].mean():.2%}")
    print(f"CPI matched if IP success  {df.loc[df.api_status.eq('success'), 'cpi_matched'].mean():.2%}")
    print(f"proxy / hosting rates      {df['proxy'].mean():.2%} / {df['hosting'].mean():.2%}")
    print(f"CPI year(s)                {sorted(df['cpi_year'].dropna().unique())}")

    raw = pd.read_csv(
        IP_LOOKUP_CSV,
        usecols=lambda column: column in {"lookup_status", "fail_reason"},
    )
    failures = raw.loc[raw["lookup_status"] != "success", "fail_reason"].value_counts()
    print("lookup failure reasons:")
    print(failures.to_string())


def mapping_check(df: pd.DataFrame) -> None:
    static = pd.read_csv(IP_COUNTRY_FILE)
    ip = df["ip_int"].to_numpy(dtype=np.int64)
    geo, covered = static_country(ip, static)

    print("\n== 2. ip-api vs static Kaggle range file ==")
    print(f"static range coverage     {covered.mean():.2%}")
    api = df["country"].astype(str).str.strip().str.lower().replace(ALIASES)
    st = geo.astype(str).str.strip().str.lower()
    both = df["api_status"].eq("success").to_numpy() & covered
    agree = (api[both].to_numpy() == st[both].to_numpy()).mean()
    print(f"comparable rows           {both.sum():,}")
    print(f"alias-normalised agreement {agree:.2%}")

    mism = pd.DataFrame({"api": api[both], "static": st[both]})
    mism = mism[mism["api"] != mism["static"]]
    print(f"residual disagreements    {len(mism):,} ({len(mism) / both.sum():.2%})")
    print(mism.value_counts().head(8).to_string())

    # floor vs round sensitivity of the float -> int conversion
    rnd = df["ip_address"].round().astype(np.int64).to_numpy()
    geo_r, _ = static_country(rnd, static)
    print(f"floor vs round agreement  {(geo.astype(str) == geo_r.astype(str)).mean():.2%}")


def generator_check(df: pd.DataFrame) -> None:
    ip = df["ip_int"].to_numpy(dtype=np.int64)
    octet = pd.Series(ip >> 24)
    print("\n== 3. is ip_address real or synthetic? ==")
    print("first-octet share 0-9 (%):", [round(100 * (octet == i).mean(), 2) for i in range(10)])
    print(f"octets 224-255 (multicast/reserved) {100 * (octet >= 224).mean():.2f}%  "
          f"(uniform-random expectation 12.50%)")
    print(f"public unicast 1-223                {100 * ((octet >= 1) & (octet <= 223)).mean():.2f}%  "
          f"(lookup success {100 * df['api_status'].eq('success').mean():.2f}%)")


def signal_check(df: pd.DataFrame) -> None:
    test = cast(pd.DataFrame, df.loc[df["split"] == "test"])
    new = cast(pd.DataFrame, test.loc[test["users_per_device"] == 1])
    print("\n== 4. signal in the test new-device cohort ==")
    print(f"rows {len(new):,} | fraud {int(new['class'].sum()):,} | rate {new['class'].mean():.2%}")

    table = pd.crosstab(new["country"], new["class"])
    table = table[table.sum(axis=1) >= 50]
    _, p, _, _ = chi2_contingency(table)
    print(f"country vs fraud chi-square (countries n>=50, k={len(table)}): p={p:.3f}")

    q = cast(pd.Series, pd.Series(pd.qcut(new["cpi_score"], 5, duplicates="drop")))
    print("\nCPI quintile fraud rate:")
    by_quintile = pd.DataFrame(
        {"band": q, "class": cast(pd.Series, new["class"])}
    )
    print(by_quintile.groupby("band", observed=True)["class"].agg(n="size", rate="mean").assign(
        rate=lambda d: (100 * d["rate"]).round(2)).to_string())

    print("\nunivariate AUC (new-device test):")
    rows = []
    for col in [c for c in test.columns if c not in NON_FEATURE_COLUMNS
                and c not in {"ip_int", "ip_address", "api_status", "country",
                              "purchase_time", "proxy", "hosting"}]:
        vals = cast(pd.Series, new[col])
        if vals.nunique(dropna=True) < 2:
            continue
        auc = roc_auc_score(new["class"], vals.fillna(vals.median()))
        rows.append((col, auc, abs(auc - 0.5)))
    print(pd.DataFrame(rows, columns=pd.Index(["feature", "auc", "dist_from_0.5"]))
          .sort_values("dist_from_0.5", ascending=False).round(4).to_string(index=False))


def ablation(df: pd.DataFrame) -> None:
    base = [c for c in df.columns if c not in NON_FEATURE_COLUMNS
            and c not in {"purchase_time", "ip_int", "ip_address", "api_status",
                          "country", "proxy", "hosting", "cpi_year"}]
    internal = [c for c in base if c not in EXTERNAL]
    train = cast(pd.DataFrame, df.loc[df["split"] == "train"])
    test = cast(pd.DataFrame, df.loc[df["split"] == "test"])

    def fit(cols, seed=42):
        pipe = Pipeline([
            ("pre", build_preprocessor(scaler=None, feature_cols=cols)),
            ("clf", HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                min_samples_leaf=50, l2_regularization=1.0,
                class_weight="balanced", random_state=seed)),
        ])
        pipe.fit(train[cols], train["class"])
        s = pipe.predict_proba(test[cols])[:, 1]
        new = test["users_per_device"].eq(1).to_numpy()
        return (average_precision_score(test["class"], s), roc_auc_score(test["class"], s),
                average_precision_score(test.loc[new, "class"], s[new]),
                roc_auc_score(test.loc[new, "class"], s[new]))

    print("\n== 5. ablation on test (PR-AUC / ROC | new-device PR-AUC / ROC) ==")
    for label, cols in (("full 19", base), ("internal 14", internal),
                        ("external 5", EXTERNAL),
                        ("device+ip counts", ["users_per_device", "users_per_ip"])):
        pr, roc, npr, nroc = fit(cols)
        print(f"{label:18s} all {pr:.4f}/{roc:.4f} | new {npr:.4f}/{nroc:.4f}")

    print("\n5-seed check (mean ± std on test):")
    for label, cols in (("full 19", base), ("internal 14", internal)):
        vals = np.array([fit(cols, seed) for seed in range(42, 47)])
        print(f"{label:18s} all {vals[:, 0].mean():.4f} ± {vals[:, 0].std():.4f} | "
              f"new {vals[:, 2].mean():.4f} ± {vals[:, 2].std():.4f}")


def country_map_check(df: pd.DataFrame) -> None:
    cmap = pd.read_csv(COUNTRY_MAP_CSV)
    cpi = pd.read_csv(CPI_CSV)
    api = set(df.loc[df.api_status.eq("success"), "country"].dropna())
    unmapped = sorted(api - set(cmap["geo_country"]))
    resolved = cast(pd.DataFrame, df.loc[df["api_status"].eq("success")])
    print("\n== 6. country-map coverage ==")
    print(f"API countries {len(api)} | mapped {len(api & set(cmap['geo_country']))} | "
          f"unmapped {len(unmapped)}")
    resolved_country = cast(pd.Series, resolved["country"])
    print(f"share of resolved rows from unmapped countries "
          f"{resolved_country.isin(unmapped).mean():.2%}")
    print(f"map targets absent from cpi.csv: "
          f"{sorted(set(cmap['cpi_country'].dropna()) - set(cpi['country']))}")


def main() -> None:
    df = load()
    coverage(df)
    mapping_check(df)
    generator_check(df)
    signal_check(df)
    ablation(df)
    country_map_check(df)


if __name__ == "__main__":
    main()
