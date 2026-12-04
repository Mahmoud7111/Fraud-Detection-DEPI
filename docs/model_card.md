# Model Card

_Owner: Dev D (Tasks T5.4, T5.5, T5.6)._

---

## Model summary

| Field | Value |
|---|---|
| **Task** | Binary classification (fraud = 1, legitimate = 0) |
| **Algorithm** | `HistGradientBoostingClassifier` (`hgb_lr0.05_l15_leaf50`, full 19-feature mode) |
| **Framework** | scikit-learn Pipeline + joblib |
| **Saved as** | `models/fraud_pipeline.joblib` |
| **Input spec** | `models/input_spec.json` |
| **Threshold** | `0.511358` — `models/threshold.json` |
| **Threshold set on** | Validation data only |
| **Date trained** | `2026-11-28` |

The training script supports two feature modes via `--feature-mode`:
- **`full` (default, 19 features):** Uses all engineered features in `data/processed/features.csv`, including point-in-time `users_per_device` and `users_per_ip` counts, IP intelligence (`is_proxy`, `is_hosting`, `ip_lookup_ok`), and country `cpi_score`.
- **`checkout` (12 features):** Uses only the 12 checkout-derived features in `src/modeling/order_inputs.py` (`purchase_time`, `purchase_value`, optional `signup_time`, `age`, `sex`, `source`, `browser`).

---

## Training data

| Field | Value |
|---|---|
| Dataset | Fraud_Data.csv (Kaggle, ~2015 e-commerce transactions) |
| Train rows | 105,778 |
| Validation rows | 22,666 |
| Test rows | 22,668 |
| Fraud rate (train) | 11.42% |
| Fraud rate (validation) | 4.59% |
| Fraud rate (test) | 4.56% |
| Split strategy | See `docs/split_strategy.md` |
| Random seed | 42 |

Split counts and class balance were verified on the cleaned dataset using the
same assignment function as the feature generation script.

---

## Experiment comparison (validation set — Full 19 features)

| Model | PR-AUC | ROC-AUC | F1 (default 0.5) | Precision | Recall |
|---|---|---|---|---|---|
| Majority Class (baseline) | 0.0459 | 0.500 | 0.000 | 0.000 | 0.000 |
| **HistGradientBoosting (`hgb_lr0.05_l15_leaf50`)** | **0.1392** | 0.616 | **0.262** | 0.240 | 0.288 |
| Random Forest (`d8_leaf50`) | 0.1379 | **0.627** | 0.260 | 0.236 | 0.289 |
| Decision Tree (`d12_leaf100`) | 0.1293 | 0.618 | 0.242 | 0.230 | 0.256 |
| Logistic Regression (`C=10`) | 0.1192 | 0.629 | 0.240 | 0.233 | 0.248 |
| SVM (5k stratified sample) | 0.1066 | 0.621 | 0.004 | 0.091 | 0.002 |
| KNN (`k=21, distance`) | 0.0602 | 0.545 | 0.000 | 0.000 | 0.000 |

**Selected (Full mode):** `hgb_lr0.05_l15_leaf50` — highest validation PR-AUC (**0.1392**, ~3.03× baseline `0.0459`) with native handling of missing `cpi_score` values and no scaling distortion. Values are the latest run per candidate in the `fraud-detection` MLflow experiment.

---

## Test-set results (one look only — T5.5, Full 19 features)

| Metric | Value |
|---|---|
| PR-AUC | 0.1461 |
| ROC-AUC | 0.6611 |
| Precision | 0.2276 |
| Recall | 0.3433 |
| F1 | 0.2737 |
| Frauds in top 10 | 3 |
| Frauds in top 50 | 17 |
| Frauds in top 100 | 34 |
| Flagged share | 6.88% |
| TP / FP / TN / FN | 355 / 1,205 / 20,429 / 679 |

Source: the `selected_model` run in MLflow (threshold `0.511358`, logged 2026-11-28). The test split was scored once, after the threshold was fixed on validation.

Operating points and cost: top 1% of ranked orders = **33.0% precision (7.2× random)**, top 5% = **23.7% (5.2×)**; a cost table with editable parameters is in `docs/instructor_summary.md` §5. Every experiment that led to this model, including the negative ones, is recorded in `docs/experiments_log.md`.

---

## Presentation Story: Full (19 Features) vs. Checkout-Only (12 Features)

> [!IMPORTANT]
> **Key Finding for Final Presentation (T5.3 / T7.3):** Checkout form fields alone (`purchase_value`, `age`, `sex`, `source`, `browser`, `seconds_since_signup`) carry almost no fraud signal on unseen non-burst transactions. Adding **point-in-time device/IP sharing counts** (`users_per_device` $r = +0.506$, `users_per_ip` $r = +0.501$) is what unlocks real fraud detection.

| Metric (Held-Out Test Set) | Checkout-Only (12 features) | Full Engineered (19 features) | Impact |
|---|---|---|---|
| **Best Model** | `decision_tree_d12_leaf100` | `hgb_lr0.05_l15_leaf50` | — |
| **Validation PR-AUC** (baseline `0.0459`) | `0.0490` (+6.7%) | **`0.1392`** (**3.03×**) | **+0.0902 lift** |
| **Test PR-AUC** | `0.0474` | **`0.1461`** | **3.08× higher** |
| **Test ROC-AUC** | `0.5143` (near random) | **`0.6611`** | **+0.1468** |
| **Test Precision** | `0.0462` | **`0.2276`** | **4.9× higher** |
| **Test Recall** | `0.9023` (flags almost everything) | `0.3433` | Targeted |
| **Test F1** | `0.0879` | **`0.2737`** | **3.1× higher** |
| **Flagged Share (Review Queue)** | `89.05%` (unusable) | **`6.88%`** (actionable) | **12.9× fewer false flags** |
| **Frauds in Top 10 / 50 / 100** | `0 / 3 / 7` | **`3 / 17 / 34`** | **~5× more frauds caught in the top 100** |
| **TP / FP / TN / FN** | `933 / 19,253 / 2,381 / 101` | `355 / 1,205 / 20,429 / 679` | **18,048 fewer false alarms** |

### Takeaway for Stakeholders
- **Without device/IP history (`--feature-mode checkout`):** To catch fraud, the model has to flag **89% of all orders** (`19,253` false positives on test), which breaks manual review capacity.
- **With point-in-time device/IP counts (`--feature-mode full`):** Review workload drops to **6.88%** of orders while precision jumps **4.9×** (`4.6% → 22.8%`) and **34 frauds** are surfaced in the top 100 ranked orders (vs. `7` without enrichment).
- **Production implication:** Stage B (or any live merchant deployment) **must** maintain a low-latency point-in-time lookup for `users_per_device` and `users_per_ip` at checkout time rather than relying on form fields alone.

---

## T5.3 — Dedicated IP and CPI ablation (validation split)

The table above changes several feature groups at once. This study holds the champion fixed (`hgb_lr0.05_l15_leaf50`) and removes one group at a time, so the effect of the external sources is isolated. Validation split only; the test split is not used.

| Configuration | Features | PR-AUC | Delta PR-AUC | ROC-AUC | F1@0.5 | Precision | Recall | Flagged | Top-10/50/100 |
|---|---|---|---|---|---|---|---|---|---|
| full | 19 | 0.1392 | +0.0000 | 0.6160 | 0.2618 | 0.2404 | 0.2875 | 5.49% | 2/17/35 |
| no_ip | 16 | 0.1374 | -0.0019 | 0.6134 | 0.2611 | 0.2392 | 0.2875 | 5.51% | 3/13/31 |
| no_cpi | 17 | 0.1363 | -0.0030 | 0.6151 | 0.2606 | 0.2390 | 0.2865 | 5.50% | 2/19/35 |
| no_ip_no_cpi | 14 | 0.1331 | -0.0062 | 0.6137 | 0.2617 | 0.2402 | 0.2875 | 5.49% | 1/13/37 |
| no_counts | 17 | 0.0485 | -0.0907 | 0.5102 | 0.0000 | 0.0000 | 0.0000 | 0.00% | 0/4/4 |
| checkout_only | 12 | 0.0473 | -0.0920 | 0.5050 | 0.0000 | 0.0000 | 0.0000 | 0.00% | 0/0/4 |

**Decision D5b — keep IP and CPI.** Removing the IP group costs 0.0019 PR-AUC, removing CPI costs 0.0030, and removing both costs 0.0062. The signs are consistent and the combined loss is roughly the sum of the parts, so both sources add a small but positive signal. They are also available at checkout (an IP lookup and a stored annual CPI table), so the cost of keeping them is low. The differences are small enough that they should be described as marginal, not decisive.

**The counts are the model.** Removing `users_per_device` and `users_per_ip` collapses validation PR-AUC from 0.1392 to 0.0485 — essentially the majority-class baseline (0.0459) and 0.0907 below the full model. The 12-feature checkout-only configuration reproduces the same collapse (0.0473). This is the quantitative confirmation of the presentation story: the point-in-time shared-device/IP counts carry almost all of the out-of-sample discrimination, while the external IP/CPI sources contribute a modest increment.

**Reproduce:** `python scripts/06_ablation.py`. Every configuration is logged to MLflow as `ablation_<configuration>`.

---

## Limitations

- Trained on ~2015 transaction data. Fraud patterns may have changed.
- The saved Stage A model uses all 19 engineered features, including the 2026 IP/CPI snapshot and the point-in-time `users_per_device` / `users_per_ip` counts. The counts need a history table at scoring time; without it, `score_orders()` uses first-sighting values (1), which is the documented offline first-sighting value.
- `is_proxy`, `is_hosting` and `cpi_score` are a November-2026 snapshot applied to 2015 orders (anachronism). This is not target leakage — the snapshot is uniform across rows and never touches `class` — but it caps external validity.
- The January-2015 instant-purchase burst is 7,600 rows, 100% fraud, and 53.7% of all labelled fraud; it is train-only and cannot occur at scoring time. Report metrics with and without the burst cohort (`src/diagnostics.py`).
- The threshold was chosen for this dataset's base fraud rate and would need recalibration for a merchant with a different rate.
