# Improvement Search — Model & Feature Sweep

_Owner: Dev A (instructor follow-up). Branch: `Test_new`. Date: 2026-12-03._

> **Status: experiment only.** Nothing here changes the frozen contracts, `features.csv`,
> the champion model, or `models/`. The saved Stage A model is still
> `hgb_lr0.05_l15_leaf50` with threshold `0.511358`.

> **Bottom line:** 47 configurations were tried — HGB grids, monotonic constraints,
> class-weight variants, XGBoost, Random Forest, ExtraTrees, Logistic Regression,
> feature subsets and interactions, time-decay weights, separate new/shared-device
> models, an IsolationForest feature, and ensembles. **No candidate beats the champion
> on validation by more than noise, and no validation gain survives on test.** The
> ceiling is the information in the 19 frozen features, not the model.

---

## Method

| Item | Value |
|---|---|
| Script | `scripts/12_exhaustive_search.py` |
| Rows | 151,112 (14,151 frauds) |
| Split | existing chronological `split` column (earliest 70% / next 15% / latest 15%) |
| Features | frozen 19 (Contract C5), except the explicitly labelled subsets |
| Model selection | **validation PR-AUC only** |
| Test | reported once per candidate, never used to choose |
| Seed noise | validation std **0.003–0.004**, test std **0.001–0.002** (measured across seeds 42–46) |

Results were saved to `data/processed/exhaustive_search.csv` (git-ignored).

---

## Best result per model family (validation-selected)

| Family | Best configuration | Valid PR-AUC | Test PR-AUC |
|---|---|---:|---:|
| **HGB (champion family)** | `class_weight={0:1, 1:21}` | **0.1437** | 0.1466 |
| HGB (next) | `max_iter=500`, leaves 7, leaf 100 | 0.1402 | 0.1471 |
| Random Forest | `max_depth=8`, leaf 50 | 0.1358 | 0.1494 |
| Ensemble | probability mean of best per family | 0.1354 | 0.1423 |
| XGBoost | `depth=5`, `min_child_weight=10`, `pos_weight=21` | 0.1326 | 0.1504 |
| Logistic Regression | `C=1.0`, balanced | 0.1191 | — |
| ExtraTrees | `max_depth=12`, leaf 20 | 0.1144 | — |
| Regime split (new vs shared device) | two HGB models | 0.0365 | — |

## Top 12 by validation PR-AUC

| Model | Features | Valid PR-AUC | Test PR-AUC | Valid top-1% | Test top-1% |
|---|---|---:|---:|---:|---:|
| `hgb_cw_21` | 19 | **0.1437** | 0.1466 | 37.0% | 34.4% |
| `hgb_grid_6` (leaves 7) | 19 | 0.1402 | 0.1471 | 36.1% | 34.4% |
| `hgb_grid_4` (leaves 7) | 19 | 0.1402 | 0.1471 | 36.1% | 34.4% |
| `hgb_monotonic_counts` | 19 | 0.1398 | 0.1445 | 35.7% | 32.2% |
| `hgb_grid_11` (leaves 63) | 19 | 0.1394 | 0.1393 | 34.4% | 30.4% |
| `hgb_grid_8` | 19 | 0.1393 | 0.1475 | 36.1% | 29.5% |
| **`hgb_champion`** | 19 | 0.1392 | **0.1461** | 36.6% | 33.0% |
| `hgb_grid_3` (lr 0.10) | 19 | 0.1392 | 0.1454 | 35.2% | 34.4% |
| `hgb_interactions` | 19 + 10 | 0.1389 | 0.1488 | 36.6% | 33.5% |
| `hgb_cw_10` | 19 | 0.1383 | 0.1471 | 36.1% | 33.0% |
| `hgb_grid_10` (l2=10) | 19 | 0.1380 | 0.1506 | 36.1% | 35.2% |
| `hgb_grid_0` | 19 | 0.1378 | 0.1452 | 34.8% | 33.0% |

## Candidates that win on test but lose on validation

Several configurations have a higher **test** PR-AUC than the champion, but all of them
are worse on validation, so choosing them would be selecting on test:

| Model | Valid PR-AUC | Test PR-AUC | Verdict |
|---|---:|---:|---|
| `rf_d8_leaf20` | 0.1346 | 0.1522 | −0.0046 on validation |
| `hgb_grid_10` (l2=10) | 0.1380 | 0.1506 | −0.0012 on validation |
| `xgb_d5_mcw10_spw21` | 0.1326 | 0.1504 | −0.0066 on validation |
| `rf_d8_leaf50` | 0.1358 | 0.1494 | −0.0034 on validation |
| `hgb_time_decay_90d` | 0.1364 | 0.1489 | −0.0028 on validation |

A test-only gain of +0.004–0.006 with a validation loss is the definition of noise in a
22,668-row test set with ~1,034 frauds. It is not evidence that the model is better.

## Seed stability of the top three candidates

The top validation candidates were retrained across seeds 42–46
(`scripts/13_seed_check_top_candidates.py`) to check whether any edge is stable:

| Candidate | Valid mean ± std | Test mean ± std | Test top-1% mean |
|---|---|---:|---:|
| **Champion** (`balanced`) | 0.1396 ± 0.0031 | 0.1481 ± 0.0022 | 33.5% |
| `cw_21` (`{0:1, 1:21}`) | 0.1398 ± 0.0042 | 0.1494 ± 0.0024 | 34.8% |
| `leaves7_500` | 0.1401 ± 0.0031 | 0.1487 ± 0.0013 | 34.5% |

The seed-42 validation advantage of `cw_21` (`0.1437` vs `0.1392`) **disappears across
seeds**: `0.1398` vs `0.1396`, a `+0.0002` difference against a `0.003–0.004` standard
deviation. The test difference is also inside noise. `leaves7_500` is statistically
identical to the champion. There is no candidate to promote.

---

## What was tried

- **HGB grid (12):** depth/leaves 7–63, learning rate 0.03–0.10, 250–800 iterations,
  `min_samples_leaf` 20–100, L2 0–10.
- **Monotonic constraints:** `users_per_device` and `users_per_ip` cannot lower risk.
- **Class weights:** positive weight 5, 10, 21, plus the champion's `"balanced"`.
- **XGBoost (8):** depth 3–5, `min_child_weight` 10–50, `scale_pos_weight` 1–21.
- **Random Forest / ExtraTrees (8):** depth 8–None, leaf 20–50.
- **Logistic Regression (3):** `C` 0.01–1.0, robust scaling, balanced.
- **Feature subsets:** counts-only, counts+, no-weak-IP, 10 point-in-time interactions
  (log counts, counts ratio, new-device flag, night flag, hour sin/cos, value/user).
- **Time-decay weights:** half-life 30/90/180 days.
- **Regime models:** separate HGB for new devices vs shared devices.
- **IsolationForest:** anomaly score added as a 20th feature.
- **Ensembles:** rank mean and probability mean of the best model per family.

None produced a validation gain that held on test.

---

## Why this is the ceiling

The bottleneck is not the model. On the chronological test set:

| Test group | Rows | Frauds | Fraud rate | Model PR-AUC | Model ROC |
|---|---:|---:|---:|---:|---:|
| New device (`users_per_device == 1`) | 21,075 | 669 of 1,034 (64.7%) | 3.17% | 0.0353 | 0.5205 |
| Shared device (`users_per_device >= 2`) | 1,593 | 365 of 1,034 (35.3%) | 22.91% | 0.2760 | 0.5572 |

Nearly two thirds of the frauds (64.7%) look statistically identical to legitimate orders in the 19
columns: same price, age, browser, source and country score, with no prior device or IP
history. No amount of hyperparameter search can separate rows that carry the same
information. Genuine gains require data the dataset does not have (card BIN/issuer, 3DS,
email age, device fingerprint, billing/shipping/IP mismatch, login history, chargebacks).

---

## Recommendation

- **Keep `hgb_lr0.05_l15_leaf50`** and the chronological split.
- **Do not** replace the champion with a test-selected configuration; that would be
  tuning on the test set and would not reproduce.
- Report the ceiling analysis, not a search over noise. The honest number is **0.1461**.
- If a robustness check is needed, the secondary view is burst-free chronological
  (0.1404) or burst-free chronological + upsample (0.1392), documented in
  `docs/imbalance_split_study.md`.

---

## Reproduce

```bash
python scripts/12_exhaustive_search.py
python scripts/13_seed_check_top_candidates.py
```

Both write CSVs under `data/processed/` (git-ignored) and print the tables above.
