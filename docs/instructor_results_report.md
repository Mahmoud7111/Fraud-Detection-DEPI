# Complete Fraud Screening Guide, Experiments & Instructor Report

**Project:** E-Commerce Transaction Fraud Screening (DEPI Data Science Capstone — Stage A)  
**Who this document is for:**
1. **You (the developer):** A clear, plain-English walkthrough of *every* step, number, feature, model, and experiment in the project.
2. **Your Instructor:** Full evidence of our leak-free methodology, before/after benchmarks, and open questions for Stage A sign-off.

---

> ## ⚠️ Read this first
>
> **Your score is not broken.** Most fraud orders in this dataset look exactly like normal orders, so `0.1461` is the **ceiling of this dataset**, not a pipeline bug.
>
> - **64.7% of test frauds are on a brand-new device (669 of 1,034).** In that group the fraud rate is **3.17%**, and every feature (price, age, browser, country, etc.) is statistically identical between fraud and normal. The model scores **0.035** there — almost random — and that is expected.
> - **The other 35.3% (shared devices, 365 of 1,034) is where the model works:** **22.9%** fraud, PR-AUC **0.276**.
> - **Every legitimate fix was tested** (XGBoost, burst weighting, 10 behavioral features, extra features, ensembles, refit, tuning). All moved the result by **≤0.003** — inside random noise.
> - **There is no code fix left with this data.** A materially higher score needs new data (card checks, repeat-customer history, shipping address) — that is **Stage B**.
>
> **The result to present:** at **1% review capacity, 33.0% precision (7.2× random)**; at 5%, 23.7% (5.2×); top-100 catches 34 frauds, top-1,000 catches 249. Full evidence in **Section 7, Steps 3–4**.

---

## 1. The Big Picture: What This Project Does

When a customer places an order, we want to output a **risk score between `0.0` and `1.0`** at the exact second the order is placed:
- If `risk_score >= threshold` (`0.5114`), `review_flag = True` → the order goes to a **human fraud analyst** to review.
- Orders are also **ranked** from highest risk (`rank = 1`) to lowest risk so if the review team only has time to check 50 or 100 orders a day, they check the riskiest ones first.

### How the Pipeline Flows End-to-End
1. **Raw Data (`data/raw/Fraud_Data.csv`):** `151,112` e-commerce orders from 2015 (`136,961` legitimate, `14,151` fraud = `9.36%` fraud).
2. **External Enrichment (`scripts/01_collect_ips.py`, `02_scrape_cpi.py`, `03_build_dataset.py`):**
   - Look up `143,510` unique IP addresses (`122,975` resolved = `85.7%`) to get country, `proxy`, and `hosting` flags (`data/interim/ip_lookup.csv`).
   - Scrape Transparency International's Corruption Perceptions Index (CPI) for `182` countries (`data/interim/cpi.csv`) and map country names (`data/interim/country_name_map.csv`).
   - Save the human-readable enriched table in `data/processed/transactions_merged.csv` (`151,112` rows, `24` columns).
3. **Feature Engineering & Split (`scripts/04_build_features.py`, `src/features.py`):**
   - Sort all rows chronologically by `purchase_time`.
   - Split into **Train (70%)**, **Valid (15%)**, **Test (15%)** inside `data/processed/features.csv` (`22` columns: `transaction_id`, `class`, `split`, plus **19 numeric features**).
   - Remove all raw IDs (`user_id`, `device_id`, `ip_address`, `ip_int`) and ensure **zero future leakage**.
4. **Model Training & Selection (`scripts/05_train.py`, `src/modeling/pipeline.py`):**
   - Train all model families on `Train`, compare them on `Valid`, pick the best model and threshold on `Valid`, and check the final score **once** on `Test`.
   - Save the winning model package to `models/fraud_pipeline.joblib`, `models/input_spec.json`, and `models/threshold.json`.
5. **Live Scoring & App (`src/scoring.py`, `app/streamlit_app.py`):**
   - Take raw CSV orders or a single order from the UI, validate them (`app/validation.py`), compute the exact same 19 features, and return `risk_score`, `rank`, and `review_flag`.

---

## 2. Why We Split by Time (and Where `test.csv` Is)

There is **no separate `test.csv` file**. All `151,112` rows live in one file (`data/processed/features.csv`) with a column named `split` (`"train"`, `"valid"`, or `"test"`).

| Split | Date Range (2015) | Rows | Frauds | Fraud Rate | What it is used for |
|---|---|---|---|---|---|
| **Train (70%)** | Jan 01 – Aug 05 | 105,778 | 12,077 | **11.42%** (`4.56%` without Jan burst) | Models learn patterns here |
| **Valid (15%)** | Aug 05 – Sep 14 | 22,666 | 1,040 | **4.59%** | Compare models, tune settings, pick the `threshold` |
| **Test (15%)** | Sep 14 – Dec 16 | 22,668 | 1,034 | **4.56%** | Final exam ("one look only") — never used for tuning |

### Why NOT a Random 80/20 Split?
In real life, you train on **past** orders to catch **future** fraud. If you shuffle rows randomly, future fraud patterns from November leak into training and January's synthetic bot burst leaks into testing — giving fake high scores (`0.95+`) that collapse in production.

---

## 3. Two Hidden Secrets in This Dataset (`docs/data_audit.md`)

### Secret 1: Every `user_id` Buys Only Once
- There are `151,112` rows and **`151,112` distinct `user_id`s**. No customer ever makes a second purchase.
- **What this means:** Classic per-customer features (*"spend compared to customer's average"*, *"orders this customer made in the last hour"*, *"distance from customer's last order"*) **do not exist** here. Only **`device_id`** and **`ip_address`** repeat across orders.

### Secret 2: The January 1-Second Bot Burst (`7,600` Rows) & "Burst Echo" (`811` Rows)
- Between **Jan 1 and Jan 13, 2015**, there are `7,600` rows where `purchase_time - signup_time == 1 second` **exactly**.
- **100% of them (`7,600 / 7,600`) are fraud** — that's **53.7% of all frauds in the dataset**, and **all 7,600 sit inside `Train`**. `Valid` and `Test` have **0** rows under 60 seconds.
- **What is a "Burst Echo (811 rows)"?**
  - Imagine in January, a bot used device `DEV_999` **15 times in 15 seconds** (all fraud). So `users_per_device` for `DEV_999` reached `15`.
  - Months later, **811 normal orders** happened to reuse some of those same January device IDs. Because `users_per_device` counts all past orders on that device, those normal orders suddenly have `users_per_device = 16`, even though they only have a normal `4.81%` fraud rate.
  - The model sees `16` and thinks *"Bot!"* — causing **false alarms**. That aftershock from January's bots is the **Burst Echo**.

---

## 4. All 19 Features Explained (and What "Point-in-Time" Means)

"Point-in-time" means when scoring an order at 2:00 PM on March 5, the feature can **only** look at orders from **before or at 2:00 PM on March 5** — never future orders.

- **12 Checkout Features** (from the order form): `seconds_since_signup`, `hour_of_day`, `day_of_week`, `purchase_value` (`$9–$154`), `age` (`18–76`), `sex_male`, `source_ads`, `source_seo`, `browser_chrome`, `browser_firefox`, `browser_ie`, `browser_safari`.
- **5 IP & Country Features** (from IP lookup + CPI): `ip_lookup_ok`, `is_proxy`, `is_hosting`, `cpi_score` (`0–100`, `15.2%` missing → median-imputed), `cpi_matched`.
- **2 Point-in-Time Sharing Counts** (`src/features.py::_expanding_distinct_users`):
  - `users_per_device` — distinct `user_id`s seen on this `device_id` up to and including this order. **#1 signal in the dataset:** outside bursts, `users_per_device == 1` has `3.82%` fraud, while `users_per_device == 2` jumps to **`23.14%` (~6× higher)**.
  - `users_per_ip` — distinct `user_id`s seen on this `ip_int` up to and including this order (mostly fires on Jan bursts).

*(Raw IDs `user_id`, `device_id`, `ip_address`, `ip_int`, and `transaction_id` are **never** fed to any model.)*

---

## 5. Metrics & the `0.5114` Threshold Explained With Real Numbers

### Why We Never Use Accuracy
On Test (`22,668` orders), **95.44%** of orders are legitimate (`21,634` vs `1,034` frauds). A useless model that says *"Not Fraud"* for everything gets **95.44% accuracy** and catches **0 frauds**.

### Our Official Model Scores (`hgb_lr0.05_l15_leaf50`)
- **Official Validation PR-AUC = `0.1392`** (on `22,666` valid rows, `Aug 5 – Sep 14`)
- **Official Test PR-AUC = `0.1461`** (on `22,668` test rows, `Sep 14 – Dec 16`)
- **Test Confusion Matrix at `threshold = 0.5114`:**
  - **TP = `355`** (real frauds caught) | **FP = `1,205`** (innocent orders falsely flagged)
  - **TN = `20,429`** (innocent orders passed) | **FN = `679`** (real frauds missed)
- **What those numbers mean:**
  - **Flagged Share = `6.88%`** (`(355 + 1,205) / 22,668`) — only ~7% of orders go to human review.
  - **Precision = `22.76%`** (`355 / 1,560`) — ~1 in 4.4 flagged orders is real fraud (**5× better** than `4.56%` random guessing).
  - **Recall = `34.33%`** (`355 / 1,034`) — catches 34.3% of all frauds while reviewing only 6.88% of orders.
  - **F1 = `0.2737`** — harmonic balance of Precision and Recall.
  - **ROC-AUC = `0.6611`** — probability a random fraud scores higher than a random legit order (`0.500` = coin flip).
  - **Frauds in Top 10 / 50 / 100 = `3 / 17 / 34`** — **34 real frauds** inside the top 100 ranked test orders (vs. ~4–5 by random chance).

### Why Did We Choose `threshold = 0.5114`?
The model outputs a probability (`0.0` to `1.0`), not a Yes/No. We have to draw a cutoff line: *"Anything at or above X goes to human review."* `choose_threshold()` tested **every possible cutoff** on **Validation data only** and picked the one with the highest Validation F1 score — which landed at **`0.5114`**.

---

## 6. Every Model We Tested (Validation Set, 19 Features)

| Model Family | How It Works | Scaling | Valid PR-AUC | Valid ROC-AUC | Notes |
|---|---|---|---|---|---|
| **Majority Class** | Always predicts "not fraud" | None | `0.0459` | `0.500` | Random baseline (= valid fraud rate) |
| **KNN** (`k=21, distance`) | Looks at 21 nearest orders | `RobustScaler` | `0.0602` | `0.545` | Distance breaks down when most features are flat |
| **SVM** (`rbf, C=10`, 5k sample) | Curved margin boundary | `RobustScaler` | `0.1111` | `0.618` | Subsampled to 5k rows for Platt scaling speed |
| **Logistic Regression** (`C=1`) | One weighted linear equation | `RobustScaler` | `0.1191` (`0.1293` ex-burst) | **`0.629`** | Can't model non-linear rules (`users_per_device == 2` vs `10`) |
| **Decision Tree** (`d12_leaf100`) | Single tree of `if/else` rules | None | `0.1293` | `0.618` | Depth/leaf limits prevent Jan burst memorization |
| **Random Forest** (`d8_leaf50`) | Average of 200 trees | None | `0.1379` | `0.626` | Strong regularization (`37` frauds in valid Top-100) |
| **XGBoost** (`d4, mcw=50, spw=21`) | Boosted trees + `scale_pos_weight` | None | `0.1382` | `0.620` | Matches HGB when burst weight = `0.1` (`38` in valid Top-100) |
| **HistGradientBoosting** *(Winner)* | Fast histogram boosted trees | None | **`0.1392`** | `0.616` | **Best valid PR-AUC (3.03× baseline)**, native `NaN` handling |

---

## 7. Before & After: Everything We Tried

### Step 1 — Checkout-Only (`12` Features) vs. Full Point-in-Time (`19` Features)
| Held-Out Test Metric | Before: Checkout-Only (12 features) | After: Full Engineered (19 features) | What Changed |
|---|---|---|---|
| **Best Model** | `decision_tree_d12_leaf100` | `hgb_lr0.05_l15_leaf50` | — |
| **Test PR-AUC** | `0.0474` (near random) | **`0.1461`** | **3.08× higher** |
| **Test ROC-AUC** | `0.5143` (coin flip) | **`0.6611`** | **+0.1468** |
| **Test Precision** | `4.62%` | **`22.76%`** | **4.9× higher** |
| **Test Recall** | `90.23%` *(trap — see below!)* | `34.33%` | Targeted & usable |
| **Flagged Share** | **`89.05%`** (`20,186` orders flagged!) | **`6.88%`** (`1,560` orders flagged) | **13× fewer false flags** |
| **Frauds in Top 10 / 50 / 100** | `0 / 3 / 7` | **`3 / 17 / 34`** | **~5× more frauds caught** |
| **TP / FP / TN / FN** | `933 / 19,253 / 2,381 / 101` | `355 / 1,205 / 20,429 / 679` | **18,048 fewer false alarms** |

> **Why is `90.23%` Recall (12 features) actually WORSE than `34.33%` (19 features)?**  
> The 12-feature model got `90.23%` recall by flagging **89.05% of ALL orders** (`20,186` out of `22,668`!) as fraud — stopping `19,253` innocent customers just to catch `933` frauds. That's like an airport scanner that beeps on 9 out of 10 passengers: totally unusable (`4.62%` precision). The 19-feature model only flags `6.88%` of orders and is **5× more accurate** when it flags one.

---

### Step 2 — Our Extra Controlled Experiment (`scripts/07_reliable_improvement_study.py`)
After seeing `Test PR-AUC = 0.1461`, we tested **3 ideas** (without overwriting `models/` or `features.csv`) to see if we could push the score higher without cheating:

1. **Tried `XGBoost` (`XGBClassifier`):** Tuned with `scale_pos_weight`, `max_delta_step=1`, and `eval_metric="aucpr"`.
2. **Turned down the January bots (`burst_weight = 1.0, 0.1, 0.0`):**
   - `1.0` = normal (bots count 100%).
   - `0.1` = bots only count 1/10th as much during training, so models focus 10× more on normal non-bot fraud.
   - `0.0` = ignore January bots completely during training.
3. **Added 10 new behavioral features (`+behav_29`):** Rolling `1h`/`24h` device order counts, seconds since last order on this device/IP, first-seen flag, whether the device switched IPs or cloned `(age, sex)`, `/16` IP subnet sharing, and `signup_hour_of_day`.

#### What Difference Did It Make?

| Experiment | Valid PR-AUC | P@1% (Top 1%) | P@5% / R@5% | Top-50 / Top-100 | 3-Month Rolling Average (`mean ± std`) |
|---|---|---|---|---|---|
| **Baseline:** `hgb_balanced`, 19 feat, `burst=1.0` | `0.1392` | **36.6%** | **25.0%** / **27.2%** | `17 / 35` | `0.1167 ± 0.0158` |
| **XGBoost:** `xgb_d4_mcw50_spw21`, 19 feat, `burst=0.1` | `0.1382` | `35.2%` | `24.5%` / `26.7%` | `20 / 38` | — |
| **+10 Behavioral:** `hgb_balanced`, 29 feat, `burst=0.1` | **`0.1413`** | `33.5%` | `24.4%` / `26.6%` | **`22 / 36`** | — |
| **+10 Behavioral:** `hgb_balanced`, 29 feat, `burst=0.0` | `0.1333` | `34.8%` | `24.1%` / `26.2%` | `13 / 31` | `0.1170 ± 0.0197` |

*(Note: `0.1167` is NOT the official Valid PR-AUC — our official Valid PR-AUC is **`0.1392`** and Test PR-AUC is **`0.1461`**. `0.1167` was just the average across 3 earlier mini-months `May–Jun`, `Jul`, `Aug–Sep` used to verify whether the 10 new features actually helped.)*

#### Why Did That Happen?
1. **Why ignoring January bots helped Logistic Regression (`0.1191 → 0.1293`) & XGBoost (`0.1311 → 0.1382`), but not HGB (`0.1392`):**
   - Logistic Regression only draws **one straight line** — the 7,600 January bots pulled its line in the wrong direction. Tree models like `HistGradientBoosting` already isolate the January bots in one separate branch without hurting other branches.
2. **Why neither `XGBoost` nor the 10 new features broke `~0.14`:**
   - Across 3 different months, the 10 new features averaged `0.1170` vs `0.1167` (`+0.0003` — pure noise).
   - **Root Cause:** 67.9% of Valid+Test frauds (71.2% on valid, 64.7% on test) are **first-time orders on brand-new devices (`users_per_device == 1`)** where all new behavioral clues are empty (`last_1h = 0`, `last_seen = NaN`) and the price (`$35`), age (`33`), browser, and country score (`64`) are identical to normal customers. Without credit-card checks or repeat-customer history, **no model** can separate identical orders without leaking future data.
3. **Final Decision:** Keep Contract C5 clean at **19 features** and keep **`hgb_lr0.05_l15_leaf50`** as our Stage A model.

---

### Step 3 — Why `0.1461` Is the Information Limit (Ceiling Analysis)

> **In one sentence: your score is not broken — most fraud orders look exactly like normal orders, so `0.1461` is the ceiling of this dataset, not a pipeline bug.**

The right question is not "can we push PR-AUC higher?" but "how much signal is actually in these 19 features?" We answered it by splitting the test set by `users_per_device`:

| Test group | Rows | Frauds | Fraud rate | Model PR-AUC | Model ROC |
|---|---:|---:|---:|---:|---:|
| New device (`users_per_device == 1`) | 21,075 | 669 of 1,034 (64.7%) | 3.17% | **0.0353** | 0.5205 |
| Shared device (`users_per_device >= 2`) | 1,593 | 365 of 1,034 (35.3%) | 22.91% | **0.2760** | 0.5572 |
| All test | 22,668 | 1,034 | 4.56% | **0.1461** | 0.6611 |

For the 64.7% of frauds on a brand-new device, the model is essentially random (`0.0353` vs `0.0317` base; ROC `0.5205`). Every univariate signal inside that group is flat — purchase value, age, sex, source, browser, CPI score, proxy/hosting, hour, and signup gap all sit at roughly 3.2–3.5% fraud. Those orders are statistically indistinguishable from legitimate orders using the columns this dataset provides.

The shared-device group is where the model works: 22.9% fraud and PR-AUC `0.2760`. That is exactly what `users_per_device` / `users_per_ip` measure.

**How high could any model go?** Oracle bounds on the test split:

| Scenario | Test PR-AUC |
|---|---:|
| Random ranking | 0.048 |
| Perfect ranking of the shared-device group only, random inside the new-device group | 0.399 |
| Perfect ranking of the new-device group only, random inside the shared-device group | 0.661 |
| Perfect everywhere | 1.000 |

The current model (`0.1461`) already beats a perfect device-count split with random ranking inside each group (`0.125`). The `0.661` row is the key: a materially higher score needs **new information about new-device orders**, not a better model on the existing columns.

**Every legitimate lever was tested and none moved the test score beyond noise.** Validation seed noise is ±0.0015–0.0022:

| Change | Validation PR-AUC | Test PR-AUC | Verdict |
|---|---:|---:|---|
| Official champion, 19 features | **0.1392** | **0.1461** | baseline |
| + 10 behavioral features (`scripts/07_...`) | 0.1370 ± 0.0022 | — | slightly worse |
| + extra point-in-time features (device/IP age, devices per IP, countries per device, value ratio) | 0.1312 ± 0.0015 | — | worse |
| + country dummies | 0.1393 | — | no gain |
| XGBoost tuned | 0.129–0.132 | 0.1421 (refit) | worse / tied |
| Random Forest, 500 trees | 0.133–0.135 | — | worse |
| Ensemble HGB + XGB / RF / LogReg | 0.136–0.138 | 0.1468 | noise |
| Refit on train + valid | — | 0.1467 | noise |
| HGB without early stopping, 200 iterations | 0.1421 | 0.1422 | valid gain, no test gain |
| Burst weighting | LogReg 0.119 → 0.129; HGB unchanged | — | no gain for the champion |

> The earlier `0.1413` for the 10 behavioral features was a single-fold result. On the official three-seed validation the same feature set is `0.1370 ± 0.0022`, i.e. slightly worse than the `0.1392` baseline. The conclusion is unchanged: no gain.

**Conclusion:** the Stage A model is at the information limit of the available data. The right response is not to keep tuning; it is to report the operating point that matters and to state clearly what Stage B data would unlock.

### Step 4 — The Metric That Actually Matters: Review Capacity

A merchant does not review 22,668 orders; it reviews the top few hundred. The model's value is that the review budget is spent on the riskiest orders:

| Test operating point | Precision | Lift vs 4.56% base | Recall | Frauds caught |
|---|---:|---:|---:|---:|
| Review top 0.5% (113 orders) | 33.6% | 7.4× | 3.7% | 38 |
| Review top 1% (227 orders) | **33.0%** | **7.2×** | 7.3% | 75 |
| Review top 5% (1,133 orders) | **23.7%** | **5.2×** | 25.9% | 268 |
| Review top 10% (2,267 orders) | 17.4% | 3.8× | 38.1% | 394 |
| Top 100 ranked | 34.0% | 7.5× | 3.3% | 34 |
| Top 1,000 ranked | 24.9% | 5.5× | 24.1% | 249 |

At the saved threshold (`0.5114`), `6.88%` of orders are flagged, precision is `22.8%` (`4.9×` base), and recall is `34.3%`. For a team with 1% review capacity, **one in three flagged orders is fraud instead of one in twenty-two.** That is the defensible business result, and it does not depend on PR-AUC.

**Stage B data ask (the honest path to a higher score):** repeat-customer purchase history, card/payment verification, shipping address and distance, device fingerprint, email/phone verification, and delayed chargeback labels. The `0.661` new-device oracle bound is the quantitative justification.

---

## 8. Questions for the Instructor

1. **Accepting Honest Leak-Free Metrics:** Given that `Fraud_Data.csv` has no repeat customers (`151,112` unique `user_id`s) and a January-only bot burst, is **Test PR-AUC = 0.1461** (**3.2×** chance baseline, **7.2×** precision lift at 1% review, **5.2×** at 5% review) acceptable for Stage A as a **manual-review ranking tool**, rather than chasing inflated scores via random splits or future-leaking counts?
2. **Threshold Policy:** Should our deployed app keep the max-F1 threshold (`0.5114`, flagging `6.88%` of orders), or should we set `--max-flagged-share 0.05` (or `0.01`) to match a fixed review-team capacity?
3. **Stage B Scope:** Since `0.70+` recall requires repeat-customer order history, card/payment checks, and shipping-distance signals absent from `Fraud_Data.csv`, should Stage B focus on capturing those richer features in the multi-tenant database?
