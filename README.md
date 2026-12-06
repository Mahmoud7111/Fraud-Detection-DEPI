# Fraud Screening Project — E-Commerce Transactions

An end-to-end DEPI Data Science capstone project for detecting potentially fraudulent e-commerce purchases at the moment of order placement. The project combines transaction data, IP geolocation, country risk data, exploratory analysis, machine learning pipelines, a visual dashboard, and a deployable application.

> **Project status:** Stage A complete — pipeline, five model families, evaluation, historical dashboard and scoring app are built and tested (**131 tests passing**). Selected model: histogram gradient boosting, held-out test **PR-AUC 0.1461** at threshold `0.5114`.
>
> **Read the score correctly:** `0.1461` is the information limit of this dataset, not a bug. At 1% review capacity the model is 7.2× better than random; at 5%, 5.2×. See [Results at a glance](#results-at-a-glance), the [instructor summary](docs/instructor_summary.md), and the [experiments log](docs/experiments_log.md) for every study that led here.

---

## Business Objective

Identify purchases that should be screened or reviewed before order fulfillment while minimizing unnecessary manual review capacity on legitimate customers.

- **ML Task:** Binary classification
- **Target:** `class` (`1` = fraud, `0` = legitimate)
- **Primary Success Metric:** PR-AUC (Precision-Recall AUC) and Review Capacity (frauds caught in top-k orders, e.g. top 10, 50, 100)
- **Decision Principle:** The review threshold is chosen on **validation data only** based on the merchant's operational review capacity.

---

## Results at a Glance

Held-out test set: **22,668 orders**, 1,034 frauds (4.56%).

| Metric | Value |
|---|---|
| PR-AUC | **0.1461** (random baseline ≈ 0.046; 3.2×) |
| ROC-AUC | 0.6611 |
| Precision / recall / F1 at threshold `0.5114` | 0.2276 / 0.3433 / 0.2737 |
| Orders flagged | 1,560 (6.88%) |
| Frauds caught | 355 of 1,034 (34.3%) |
| Top-100 ranked orders | 34 frauds |

| Review capacity | Precision | Lift vs random | Frauds caught |
|---|---|---|---|
| Top 1% (227 orders) | 33.0% | 7.2× | 75 |
| Top 5% (1,134 orders) | 23.7% | 5.2× | 269 |
| Top 100 ranked | 34.0% | 7.5× | 34 |

**Why the PR-AUC is low.** 64.7% of test frauds sit on devices seen exactly once. For those orders the model has no shared-device history, and their ROC-AUC is 0.52 — close to random. A perfect device-count split with random ranking inside each group would score PR-AUC ≈ 0.125; the champion scores 0.1461, so it already extracts signal beyond that split. The remaining headroom needs new information about new-device orders, not a better model on these 19 features. Full evidence: [instructor results report, Section 7](docs/instructor_results_report.md).

**What the score is worth in practice.** At the saved threshold the queue is 6.88% of orders and catches 355 frauds. A cost table with editable review cost and missed-fraud loss is in the [instructor summary](docs/instructor_summary.md) §5; the cohort policy and Stage B data list are in §3 and §6. Every experiment behind these numbers — including the ones that did **not** work — is recorded in the [experiments log](docs/experiments_log.md).

---

## Data Sources

1. **Primary Transaction Data:**
   - Source: [Fraud E-Commerce dataset](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce) (`Fraud_Data.csv`)
   - Untouched raw file kept in `data/raw/`
   - Companion static mapping: `data/raw/IpAddress_to_Country.csv`
2. **IP Geolocation API:**
   - Source: [ip-api.com](http://ip-api.com/) batch endpoint (100 IPs/batch, max 15 requests/min)
   - Resumable collector saves progress incrementally to `data/interim/ip_lookup.csv`
3. **Country Risk Data:**
   - Source: Transparency International Corruption Perceptions Index (CPI) scraped from [Wikipedia](https://en.wikipedia.org/wiki/Corruption_Perceptions_Index)
   - Raw HTML cached in `data/interim/cpi_raw.html`, parsed table saved to `data/interim/cpi.csv`

---

## Repository Structure

```text
fraud-detection/
├── environment-dev.yml         # Local Conda development environment
├── requirements.txt            # Streamlit runtime dependencies
├── README.md                   # Project overview, setup, and instructions
├── .gitignore                  # Git ignore rules (protects data/ and credentials)
├── .github/
│   ├── workflows/ci.yml        # Continuous integration automated test runner
│   ├── pull_request_template.md# PR review checklist and contract declaration
│   └── CODEOWNERS              # Path ownership and required PR reviewers
├── data/
│   ├── raw/                    # Untouched downloads (Fraud_Data.csv, IpAddress_to_Country.csv)
│   ├── interim/                # ip_lookup.csv, cpi.csv, country_name_map.csv, transactions_clean.csv
│   └── processed/              # transactions_merged.csv, features.csv
├── notebooks/                  # Exploratory notebooks (named NN_topic_<initial>.ipynb)
├── scripts/                    # Command-line entry points executed in sequence
│   ├── 01_collect_ips.py       # Extract unique IPs and run resumable API lookup
│   ├── 02_scrape_cpi.py        # Scrape and parse CPI table; build country map
│   ├── 03_build_dataset.py     # Clean data and merge IP + CPI sources
│   ├── 04_build_features.py    # Compute point-in-time features & assign splits
│   ├── 05_train.py             # Compare model families and save the champion
│   ├── 06_ablation.py          # T5.3 IP/CPI ablation study
│   ├── 07_reliable_improvement_study.py  # Robustness checks on candidate ideas
│   ├── 09_package_deploy.py    # Slim gzipped lookups into models/ for deployment
│   ├── 10_export_dashboard_snapshot.py   # Precompute dashboard tables for deployment
│   ├── 11_imbalance_split_study.py       # Resampling and random-split study
│   ├── 12_exhaustive_search.py           # 47-configuration model/feature sweep
│   ├── 13_seed_check_top_candidates.py   # Seed stability of the top candidates
│   ├── 14_ip_cpi_diagnostics.py          # IP/CPI merge diagnosis
│   ├── 15_two_track_policy.py            # Known-device vs new-device policy
│   ├── 15a_device_gap_diagnostic.py      # Device recurrence time gaps
│   ├── 15_lookahead_counts.py            # Review-time lookahead experiment
│   ├── 16_instructor_summary.py          # One-page computed summary
│   └── 17_experiments_log.py             # Builds docs/experiments_log.md
├── src/
│   ├── config.py               # Central paths, seed (42), and API parameters
│   ├── common/                 # io.py (load_raw), ips.py (IP conversion utilities)
│   ├── collect/                # ip_lookup.py, cpi_scrape.py
│   ├── prep/                   # clean.py, merge.py
│   ├── features.py             # Point-in-time feature extraction (Contract C5)
│   ├── evaluation.py           # Standardized evaluation metrics (Contract C8)
│   ├── modeling/               # pipeline.py + experiments/ (5 model families)
│   └── scoring.py              # Live scoring interface for app (Contract C7)
├── models/                     # Champion pipeline, input spec, threshold, *.csv.gz lookups
├── dashboard/                  # Historical EDA dashboard (Streamlit + static HTML)
│   ├── analysis.py             # Shared table builders
│   ├── streamlit_dashboard.py  # Historical overview and model-results renderers
│   ├── snapshot.py             # Build/load dashboard/output/snapshot.json
│   └── output/snapshot.json    # Committed deployment data (19 KB)
├── app/                        # Live prediction application (Stage A: CSV & single order)
├── tests/
│   ├── fixtures/               # sample_transactions.csv (small committed test data)
│   └── test_*.py               # Automated pytest suite (C1-C8 contract enforcement)
└── docs/                       # Project contracts, cleaning logs, feature definitions
    ├── contracts.md
    ├── cleaning_log.md
    ├── data_sources.md
    ├── data_audit.md
    ├── features.md
    ├── feature_availability.md
    ├── split_strategy.md
    ├── evaluation_plan.md
    ├── model_card.md
    ├── preprocessing_guide.md
    ├── project_flow.md
    ├── instructor_answers.md
    ├── instructor_results_report.md
    ├── instructor_summary.md        # one-page business summary (computed)
    ├── experiments_log.md           # every experiment and its result
    ├── imbalance_split_study.md
    ├── improvement_search.md
    ├── ip_cpi_diagnostics.md
    ├── two_track_policy.md
    ├── device_gap_diagnostic.md
    └── lookahead_study.md
```

---

## Setup & Environment

### Option A: Using Conda (Recommended)

1. Open your terminal (or Miniforge / Anaconda Prompt):
   ```bash
   conda env create -f environment-dev.yml
   conda activate fraud-detection
   ```

2. Configure VS Code:
   - Press `Ctrl + Shift + P`
   - Select **Python: Select Interpreter**
   - Choose `Python ('fraud-detection': conda)`

### Option B: Using Standard Python / Pip

If using system Python or a virtual environment:
```bash
pip install pandas numpy requests beautifulsoup4 lxml scikit-learn matplotlib seaborn plotly folium sqlalchemy pytest mlflow joblib python-dotenv
```

---

## Execution Order

The data pipeline and modeling run sequentially via the scripts:

```bash
# 1. Collect IP geolocation data from API (resumable)
python scripts/01_collect_ips.py           # ✅ done — 143,510 unique IPs, 85.7% resolved

# 2. Scrape and map country CPI scores
python scripts/02_scrape_cpi.py            # ✅ done — 182 countries, 94.7% matched

# 3. Clean raw transactions and join IP + CPI data
python scripts/03_build_dataset.py         # ✅ done — 151,112 rows, 84.8% CPI matched

# 4. Generate point-in-time features with chronological train/valid/test split
python scripts/04_build_features.py        # ✅ done — 151,112 rows × 19 features; 131/131 tests passing

# 5. Compare model families, evaluate the selected model, and save it
python scripts/05_train.py                 # ✅ done — champion saved to models/ (G1 sign-off still pending)
```

### Train and hand off the model

Once `data/processed/features.csv` is ready and the modeling gate is cleared, run the training
command from the project root. To evaluate against a review budget of 5% of validation orders,
run `python scripts/05_train.py --max-flagged-share 0.05`. The default selects the threshold
with the highest validation F1. The selected model is evaluated once on the held-out test split.

MLflow tracks candidate runs in the `fraud-detection` experiment and records the final validation
and test metrics in the `selected_model` run. Copy the final metrics and limitations into
[the model card](docs/model_card.md). Give Dev C the three files in `models/` from the same run
and Dev E the held-out metrics for the dashboard.

---

## Deployment (T6.4)

One Streamlit app, `app/main.py`, with a **Home** landing page and three working pages:
**Order Screening**, **Historical Overview**, and **Model Results**. The historical dashboard keeps
its category tabs within the overview page.

A deployed checkout has no `data/` directory, so three things are committed on purpose:

| Committed file | Why |
|---|---|
| `models/fraud_pipeline.joblib`, `input_spec.json`, `threshold.json` | the app cannot score without them |
| `models/*.csv.gz` (0.8 MB) | slim IP/CPI lookups, so IP features are not silently zeroed |
| `dashboard/output/snapshot.json` (19 KB) | every chart and model number on the dashboard, precomputed |

```bash
# Rebuild the committed artefacts whenever the data or the model changes
python scripts/09_package_deploy.py            # slim lookup bundle  (~0.8 MB)
python scripts/10_export_dashboard_snapshot.py # dashboard snapshot   (~19 KB)

# Sanity-check locally
streamlit run app/main.py
```

`src.scoring` prefers `data/interim/<file>` and falls back to `models/<file>.gz`, and the dashboard
prefers the raw transactions and falls back to `snapshot.json`. Local runs and tests are unchanged;
the deployed page shows the same figures.

### Streamlit Community Cloud

Create **one** app: repository, branch, main file path `app/main.py`. `requirements.txt` holds the
pinned runtime dependencies and is installed automatically. The local Conda manifest is named
`environment-dev.yml`, so Community Cloud uses the smaller runtime requirements instead. No secrets
or environment variables are needed.

**Acceptance check (T6.4):** open the public URL on a phone or another machine, score
`app/sample_batch.csv`, and confirm scores are real decimals rather than the `0.500` placeholder.
The app shows a yellow banner when it cannot find a model, so a placeholder score can never be
mistaken for a real one.

---

## Deliverables Tracker

> [!NOTE]
> Dev A bootstrapped the full project skeleton, data pipeline, and test suite to unblock the team. Tasks completed during setup are credited to Dev A. Each teammate picks up their remaining tasks from their branch.

### Phase 1 — Foundations

| Task | Description | Owner | Status |
|---|---|---|---|
| T1.1 | Repo, structure, `environment-dev.yml`, CI, PR template, CODEOWNERS | **A** | ✅ Done |
| T1.2 | Profile primary data (shape, dtypes, nulls, balance, IPs, dates) | **A** | ✅ Done — 151,112 rows, 9.36% fraud, 143,510 unique IPs |
| T1.3 | Write and sign `docs/contracts.md` | All | ⏸ Written — needs team sign-off |
| T1.4 | Send instructor questions with real data profile | **D** | ⏸ Not sent yet |
| T1.5 | Merchant-feasibility matrix | C + E | ⏸ Template written — needs team input |
| T1.6 | Shared utilities: `load_raw()`, IP conversion, `config.py` | **A** | ✅ Done |

### Phase 2 — Collection

| Task | Description | Owner | Status |
|---|---|---|---|
| T2.1 | Validate IPs, deduplicate → `unique_ips.csv` | **A** | ✅ Done — 143,510 unique IPs |
| T2.2 | Resumable IP collector → `ip_lookup.csv` | **A** | ✅ Done — 122,975/143,510 unique IPs resolved (85.7%); 129,651 rows with country (85.8%); 736 proxy, 13,207 hosting IPs |
| T2.3 | Compare static IP-country file vs API on a sample | **B** | ✅ Done — 99.7% coverage, 81.2% exact, 89.2% alias-normalised (`docs/data_sources.md`) |
| T2.4 | Scrape Wikipedia CPI table → `cpi.csv` | **A** | ✅ Done — 182 countries |
| T2.5 | Country-name map + match-rate report | **A** | ✅ Done — 94.7% coverage (126/133) |
| T2.6 | Source notes in `docs/data_sources.md` | **A** | ✅ Done — both IP and CPI sections filled |

### Phase 3 — Cleaning & Integration

| Task | Description | Owner | Status |
|---|---|---|---|
| T3.1 | Clean primary data | **A** | ✅ Done — 151,112 rows in, 151,112 out (0 removed) |
| T3.2 | Join IP results | **A** | ✅ Done — 85.8% success (129,651 / 151,112 rows matched) |
| T3.3 | Join CPI through map | **A** | ✅ Done — 84.8% matched (128,107 / 151,112 rows) |
| T3.4 | Cleaning log | **A** | ✅ Done — 7 entries recorded in `docs/cleaning_log.md` |
| T3.5 | One-command rebuild script + data tests | **A** | ✅ Done — `transactions_merged.csv` saved |

### Phase 4 — EDA, Features & Dashboard

| Task | Description | Owner | Status |
|---|---|---|---|
| T4.1 | EDA notebook | **A** | ✅ Done — 17/17 code cells executed, no errors or warnings |
| T4.2 | Feature definitions + `src/features.py` | **A** | ✅ Done — 19 features (temporal, demographic, IP, CPI, device/IP counts) |
| T4.3 | Split strategy memo | **A** | ✅ Done — chronological 70/15/15; fraud rate shift documented |
| T4.4 | Build `features.csv` and tests | **A** | ✅ Done — 151,112 rows × 19 features; 131 tests passing |
| T4.5 | Historical dashboard draft | E | ✅ Done — `dashboard/analysis.py`, `build_dashboard.py`, Streamlit dashboard |
| T4.6 | Check dashboard numbers | B | ✅ Done — totals, fraud counts and every rate re-checked against `transactions_merged.csv` |
| T4.7 | Evaluation plan | D | 🟡 Written and reconciled with the selected model; formal Gate G1 agreement not recorded |
| T4.8 | `src/evaluation.py` and tests | **A** | ✅ Done — 8 evaluation tests passing |

### Phase 5 — Modeling

| Task | Description | Owner | Status |
|---|---|---|---|
| T5.1 | Shared training harness | D | ✅ Done — `src/modeling/pipeline.py` (`ColumnTransformer` + MLflow) |
| T5.2 | Five model experiments | A, B, C, D, E | ✅ Done — DT, LogReg, KNN, RF/HGB, XGBoost; SVM on a 5k stratified sample |
| T5.3 | Ablation (IP features, CPI) | **B** leads | ✅ Done — full `0.1392`, no_ip `0.1374`, no_cpi `0.1363`, no_ip_no_cpi `0.1331`, no_counts `0.0485`, checkout_only `0.0473` (`scripts/06_ablation.py`) |
| T5.4–5.6 | Select model, threshold, save package | D | ✅ Done — `models/fraud_pipeline.joblib` + `docs/model_card.md` |
| T5.7–5.8 | `score_orders()` + parity test | **C** | ✅ Done — `src/scoring.py` + `tests/test_scoring_parity.py` |

### Phase 6 — Delivery & Phase 7 — Documentation

| Task | Status |
|---|---|
| T6.3 App (order form + CSV upload) | ✅ Done — `app/main.py` (navigation) + `app/streamlit_app.py` (screening page) |
| T6.4 Deployment | 🟡 Repo prepared — `requirements.txt`, `models/` bundle, `scripts/09_package_deploy.py`; public Streamlit Cloud URL and external-device check pending |
| T4.5 Historical dashboard | ✅ Done — `dashboard/build_dashboard.py` → standalone HTML |
| Slides and final report | ⏸ Slides pending; `docs/instructor_results_report.md` written |

### Running Automated Tests

Run the contract verification test suite at any time:
```bash
pytest tests/ -v
```
Currently **131 passing**.

---

## Team Ownership & Split

| Dev | Core Responsibility (Stage A) | Files Owned | PR Reviewer |
|---|---|---|---|
| **A** | Project lead & full pipeline bootstrap | everything bootstrapped + `notebooks/04_eda_A.ipynb` (T4.1) & decision tree (T5.2) | C |
| **B** | Country data comparison, dashboard review & ablation lead | `docs/data_sources.md` (T2.3), `dashboard/` checks (T4.6), KNN & ablations (T5.2, T5.3) | C |
| **C** | Feature maintainer, live scoring, RF/GBM & app validation | `src/scoring.py` (T5.7–T5.8), `app/` validation (T6.3), RF/GBM (T5.2), feasibility (T1.5) | D |
| **D** | Evaluation plan, training harness, model selection & instructor comms | `docs/instructor_answers.md` (T1.4), `docs/evaluation_plan.md` (T4.7), `src/modeling/` (T5.1), logreg (T5.2), `models/` (T5.4–T5.6) | E |
| **E** | Visual dashboard & deployable application | `dashboard/` (T4.5, T6.1), `app/` UI & deployment (T6.3, T6.4), SVM (T5.2), slides (T7.3) | B |

---

## Working Rules

1. **Protected `main`:** All changes are submitted through feature branches (`dev-X/<task-name>`) and reviewed pull requests.
2. **Contracts are Frozen:** Inter-developer contracts are formally recorded in `docs/contracts.md`. Changes require full team agreement.
3. **No Raw Data in Git:** `data/` is excluded from version control via `.gitignore`. Tests run against `tests/fixtures/sample_transactions.csv`.
4. **Point-in-Time Features Only:** Features must never use information from after the transaction timestamp. Aggregations on user or device IDs are fit strictly on training splits.
5. **No Raw Identifiers in Models:** `user_id`, `device_id`, `ip_address`, and `transaction_id` are never fed into models directly.
