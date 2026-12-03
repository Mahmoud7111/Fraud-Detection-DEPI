"""
Script: 09_package_deploy.py
Task: T6.4 (deployment support)

The deployed app needs the trained model plus the saved C2/C3 lookup tables.
`data/` and `models/*.joblib` are git-ignored, so a fresh clone has neither.
This script writes *slim, gzipped* copies of exactly the columns the scorer
reads into `models/`, which IS committed:

    models/ip_lookup.csv.gz          ip_int, lookup_status, proxy, hosting, country
    models/cpi.csv.gz                country, cpi_score
    models/country_name_map.csv.gz   geo_country, cpi_country

`src.scoring` prefers `data/interim/<file>` and falls back to the bundled
`models/<file>.gz`, so local runs are unchanged and the deployed app works
from the repo alone. Nothing in `data/` is modified and no contract changes.

The trained model itself must already exist:
    python scripts/05_train.py      # writes models/fraud_pipeline.joblib etc.

Run from the project root:
    python scripts/09_package_deploy.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

# Only the columns src/scoring._load_lookups() actually reads.
LOOKUP_COLUMNS = ["ip_int", "lookup_status", "proxy", "hosting", "country"]
CPI_COLUMNS = ["country", "cpi_score"]
MAP_COLUMNS = ["geo_country", "cpi_country"]

BUNDLES = [
    (IP_LOOKUP_CSV, LOOKUP_COLUMNS, "ip_lookup.csv.gz", False),
    (CPI_CSV, CPI_COLUMNS, "cpi.csv.gz", True),
    (COUNTRY_MAP_CSV, MAP_COLUMNS, "country_name_map.csv.gz", True),
]


def _mb(path: Path) -> str:
    return f"{path.stat().st_size / 1e6:.2f} MB"


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    missing_sources = [str(src) for src, *_ in BUNDLES if not src.exists()]

    for source, columns, name, keep_as_text in BUNDLES:
        target = MODELS_DIR / name
        if not source.exists():
            print(f"SKIP {name:28s} (missing source {source})")
            continue

        table = pd.read_csv(source, low_memory=False, dtype=str if keep_as_text else None)
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise SystemExit(f"{source} is missing columns {missing} — check the C2/C3 contract")

        slim = table[columns].copy()
        slim.to_csv(target, index=False, compression="gzip")
        back = pd.read_csv(target, low_memory=False)
        if len(back) != len(slim) or list(back.columns) != columns:
            raise SystemExit(f"{target} round-trip check failed")

        print(
            f"OK   {name:28s} {len(slim):>7,} rows  "
            f"{_mb(source):>8s} -> {_mb(target):>8s}"
        )

    print("\nModel artefacts (committed, required by the app):")
    for path in (MODEL_PIPELINE, INPUT_SPEC_JSON, THRESHOLD_JSON):
        status = f"{_mb(path):>8s}" if path.exists() else "MISSING"
        print(f"  {status:>9s}  {path.relative_to(MODELS_DIR.parent)}")

    if missing_sources:
        print("\nSome sources were missing. Run the earlier pipeline steps first:")
        print("  python scripts/01_collect_ips.py && python scripts/02_scrape_cpi.py")
    if not MODEL_PIPELINE.exists():
        raise SystemExit(
            "\nmodels/fraud_pipeline.joblib is missing. Train it first: python scripts/05_train.py"
        )
    print("\nDeployment bundle ready. Commit models/ to ship it.")


if __name__ == "__main__":
    main()
