# Fraud Project: Simple Team Guide

The detailed reference is `Fraud Screening Project — Plan and Team Split.md`. This file is the short version.

> **Note:** Dev A bootstrapped the full project skeleton, data pipeline, and test suite to unblock the team. All pipeline data is ready. Each teammate picks up their remaining tasks below.
>
> **Progress snapshot (2026-11-28):** statuses reflect deliverables verified in this working tree. Team/instructor approvals, email sends, PR merges, and task-board updates are not inferred.

## The project in 5 lines

- We use the Kaggle dataset `Fraud_Data.csv` (e-commerce purchases, each labelled fraud or not fraud).
- We add a **country** for each purchase (from the ip-api website) and a **corruption score** per country (scraped from Wikipedia).
- We clean everything with **pandas and NumPy only** (no SQL, the instructor said so).
- We train a model that gives each purchase a risk score, so a store knows which orders to check first.
- We show it in a dashboard and a deployed app.

**Stage A (must finish):** all of the above, with a simple app (type one order or upload a CSV, no accounts). **Stage B (only if the instructor agrees and we have time):** a website where a store owner makes an account and sees their own data.

## The flow of work

```
Raw data ─► IP country lookup (A ✅) ─┐
        └─► Corruption score (A ✅) ───┴─► Clean and merge (A ✅) ─► Features (A ✅) ─► Model (D) ─► App and dashboard (E)
```

**All data files up to `features.csv` are already built by Dev A.**

| File | Status | Used by |
|---|---|---|
| `data/interim/ip_lookup.csv` | ✅ Ready (143,510 unique IPs; 122,975 resolved = 85.7%; 129,651 rows with country = 85.8%) | — |
| `data/interim/cpi.csv` + `country_name_map.csv` | ✅ Ready (182 countries, 94.7% matched) | — |
| `data/processed/transactions_merged.csv` | ✅ Ready (151,112 rows) | D, E |
| `data/processed/features.csv` | ✅ Ready (151,112 rows × 19 features) | D |
| `models/` + `score_orders()` | ✅ Ready (model package, scoring, and parity tests) | E (app integration) |

---

## Who does what (Stage A)

### Dev A — Project lead ✅ (bootstrap complete)

**Already done:**
- ✅ T1.1 — Repo, CI, environment, PR template, CODEOWNERS
- ✅ T1.2 — Data profile (151,112 rows, 9.36% fraud, 143,510 unique IPs, dates 2015-01 to 2015-12)
- ✅ T1.6 — Shared utilities (`load_raw()`, IP conversion, `config.py`)
- ✅ T2.1–T2.2 — IP collection (122,975/143,510 unique IPs resolved = 85.7%; 129,651 rows with country = 85.8%; 736 proxy, 13,207 hosting IPs)
- ✅ T2.4–T2.6 — CPI scrape + country map + data sources doc
- ✅ T3.1–T3.5 — Cleaned, merged, rebuilt dataset (0 rows dropped), cleaning log
- ✅ T4.2–T4.4 — 19 point-in-time features, chronological split, `features.csv`
- ✅ T4.8 — `src/evaluation.py`; 131/131 tests pass
- ✅ T4.1 — EDA notebook fully executed and reviewed (17/17 code cells, no errors)
- ✅ T5.2 — Decision Tree experiment implemented and compared

**Remaining shared follow-up:** T1.3 still needs the five developers' contract sign-offs. No Dev A-owned Stage A implementation task is currently identified as incomplete.

---

### Dev B — Country data, dashboard review + ablation lead

**Status:**
- ✅ T2.3 — Static-vs-API comparison and match rates are documented in `docs/data_sources.md`
- ✅ T4.6 — Dashboard numbers re-checked: totals, fraud counts and every `fraud_rate` match `transactions_merged.csv`
- ✅ T5.2 — KNN experiment implemented and compared
- ✅ T5.3 — Full/checkout-only and dedicated IP/CPI ablations completed; D5b is resolved

_Files:_ `docs/data_sources.md` (T2.3), review comments on E's future dashboard PR (T4.6), `src/modeling/experiments/knn.py` (T5.2), and `scripts/06_ablation.py` (T5.3).
_Gets from:_ Dev A's `ip_lookup.csv` and `features.csv` — already ready.
_Remaining:_ T4.6 dashboard-number review after a dashboard exists.

---

### Dev C — Scoring, RF/GBM experiment + app validation

**Status:**
- 🟡 T1.5 — Matrix and Stage A decisions are documented; final confirmation from C + E is still needed
- ✅ T5.2 — Random Forest / Gradient Boosting experiments implemented and compared
- ✅ T5.7 — `score_orders()` implemented in `src/scoring.py`
- ✅ T5.8 — Held-out scoring parity tests pass
- ✅ T6.3 (validation) — App input-validation helper and tests are complete; the UI is Dev E's remaining work
- ✅ T6.5 — Sample batch CSV is ready

_Files:_ `docs/feature_availability.md`, `src/modeling/experiments/rf_or_gbm.py`, `src/scoring.py`, `tests/test_scoring.py`, `app/` (validation parts).
_Gets from:_ Dev A's `features.csv` + D's saved model (`models/`).
_Remaining:_ confirm the T1.5 matrix with E. App UI work remains with Dev E.

---

### Dev D — Evaluation plan + training harness + model selection + instructor comms

**Status:**
- 🟡 T1.4 — Instructor questions and profile are drafted in `docs/instructor_answers.md`; not sent and no answers recorded
- 🟡 T4.7 — Evaluation plan is written and reconciled with the selected model; formal Gate G1 agreement is not recorded
- ✅ T5.1 — Shared training harness and MLflow logging are implemented
- ✅ T5.2 — Logistic Regression experiment implemented and compared
- ✅ T5.4–T5.6 — Model and validation threshold selected; test evaluation completed; package saved
- ⏸ T6.2 — Deployment scope awaits instructor input
- ⏸ T7.1 — README needs final status/results update
- ⏸ T7.4 — Final submission checklist remains open

_Note:_ `src/evaluation.py` and its 8 focused tests are done ✅; the full suite has 131 passing tests.
_Gets from:_ Dev A's `features.csv` (already ready).
_Remaining:_ send the instructor questions, settle deployment scope, and complete final documentation/checklist.

---

### Dev E — Dashboard and app (interface + deploy)

**Status:**
- ✅ T4.5 — Historical dashboard: `dashboard/analysis.py`, `build_dashboard.py` (static HTML) and the Streamlit dashboard
- 🟡 T1.5 — Matrix is documented; final confirmation with C remains
- ✅ T6.1 — Model-results tab in `dashboard/streamlit_dashboard.py` (PR-AUC, threshold, confusion, top-k)
- ✅ T6.3 (UI) — Order form, CSV upload, preview, and results interface in `app/streamlit_app.py`
- 🟡 T6.4 — Deployment prepared (`requirements.txt`, `models/` bundle, `dashboard/output/snapshot.json`); public URL and external-device check pending
- ✅ T5.2 — SVM experiment defined and run on a 5k stratified sample (full data stalls Platt scaling)
- ⏸ T7.3 — Slides and demo script not started

_Files:_ `dashboard/`, `app/`.
_Gets from:_ Dev A's `transactions_merged.csv` (already ready).
_Remaining:_ dashboard, app UI, deployment, SVM experiment, and presentation deliverables.

---

## Stage B (website) — only after Stage A and instructor approval

| Dev | Stage B job |
|---|---|
| A | Upload and checking endpoints |
| B | Accounts, database, saving each user's results |
| C | The scoring endpoint |
| D | Model packaging and end-to-end tests |
| E | The website pages |

---

## Notebooks — what goes where

```
notebooks/
  01_profile_A.ipynb    ← Dev A: data profiling ✅ (has output)
  04_eda_A.ipynb        ← Dev A: EDA charts ✅ (17/17 code cells executed)
  05_results_charts.ipynb ← Presentation-chart draft (not a substitute for the dashboard)
```

**Rule:** notebooks are for **exploration and charts only** — one owner, never shared.
Any code another dev depends on must be a function in `src/` with a test, not a notebook cell.
Naming: `NN_topic_<initial>.ipynb` → e.g. `04_eda_A.ipynb`, `05_model_B.ipynb`.

---

## Rules (so nobody breaks anything)

1. Nobody pushes to `main`. Make a branch (`dev-X/task-name`), open a pull request.
2. Each file has one owner. Only edit your own files. Need a change? Ask the owner.
3. The person who uses your output reviews your PR: A → C, B → C, C → D, D → E, E → B.
4. The file formats (contracts) do not change unless all five agree.
5. Reusable code goes in `src/`, not only in notebooks.
6. Data files never go into git. Scripts rebuild them.
7. New package? Add local development packages to `environment-dev.yml` and deployed runtime packages to `requirements.txt` in a pull request.
8. Blocked? Say so in the chat the same day.

## Open decisions

- D2: Is the website acceptable as the deployed app? (ask the instructor — T1.4)
- D7: When was Course 9 modeling taught? Record the date; modeling has proceeded, but the schedule is not recorded here.
- D3: Website stack (decide at start of Stage B)
- D5b: ✅ Resolved by T5.3 — keep IP/CPI (small positive lift); point-in-time counts carry most of the signal.
- D6: ✅ Resolved for Stage A — scoring uses saved lookup/CPI tables; no live API request.
- D8: ✅ Resolved — threshold 0.511358 selected by maximum validation F1.
