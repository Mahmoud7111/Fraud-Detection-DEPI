# Imbalance & Split Study

_Owner: Dev A (instructor follow-up). Branch: `Test_new`. Date: 2026-12-03._

> **Status: experiment only.** Nothing here changes the frozen contracts, `features.csv`,
> the champion model, or `models/`. The saved Stage A model is still
> `hgb_lr0.05_l15_leaf50` with threshold `0.511358`.

> **Bottom line:** neither suggestion improves the model.
> Resampling is neutral or worse. A random split raises the measured PR-AUC from
> **0.1461 to 0.6823**, but **54% of its test frauds are the January-2015 one-second
> burst**, which cannot occur at scoring time. On non-burst orders the random-split
> model scores **0.105**, below the chronological **0.1461**.

---

## Why we ran this

Instructor feedback on the low test PR-AUC:

1. Try downsampling or upsampling to correct the class imbalance.
2. A random split may be better than the chronological split, because all of the data
   is already historical and the model should learn from both older and newer rows.

We tested both with the same champion model, the same 19 features, and the same
`src.evaluation.evaluate()` function. Only the training rows and the split assignment
change.

---

## Setup

| Item | Value |
|---|---|
| Rows | 151,112 (14,151 frauds) |
| Model | `HistGradientBoostingClassifier` — `max_iter=250`, `learning_rate=0.05`, `max_leaf_nodes=15`, `min_samples_leaf=50`, `l2_regularization=1.0` |
| Features | the frozen 19 (Contract C5) |
| Chronological split | the existing `split` column: earliest 70% / next 15% / latest 15% |
| Random split | stratified 70/15/15, `random_state=42` |
| Resampling | applied to the **training rows only**; validation and test are untouched |
| Burst | `purchase_time - signup_time == 1.0` s (`src.diagnostics.instant_purchase_flag`) |
| Threshold | best validation F1 within 5% of validation orders (same rule as the champion) |

---

## Results — resampling (chronological split)

| Treatment | Train rows | Train fraud | Test PR-AUC | Top-1% precision | Top-5% precision |
|---|---:|---:|---:|---:|---:|
| `class_weight="balanced"` (champion) | 105,778 | 11.4% | **0.1461** | 33.0% | 23.7% |
| no imbalance treatment | 105,778 | 11.4% | 0.1426 | 30.8% | 23.5% |
| downsample 1:1 | 24,154 | 50.0% | 0.1374 | 27.8% | 23.1% |
| downsample to 2:1 legit:fraud | 36,231 | 33.3% | 0.1398 | 28.6% | 22.8% |
| upsample 1:1 (duplicate frauds) | 187,402 | 50.0% | 0.1459 | 35.2% | 23.8% |

### Is the upsampling top-1% gain real? No — seed check

The upsample run at seed 42 looked +2.2 pp better at top-1%, so we repeated both
configurations across five seeds:

| Seed | Baseline PR-AUC | Upsample PR-AUC | Baseline top-1% | Upsample top-1% |
|---:|---:|---:|---:|---:|
| 42 | 0.1461 | 0.1459 | 33.0% | 35.2% |
| 43 | 0.1479 | 0.1464 | 34.8% | 30.4% |
| 44 | 0.1460 | 0.1447 | 34.8% | 31.3% |
| 45 | 0.1491 | 0.1433 | 31.3% | 33.0% |
| 46 | 0.1514 | 0.1433 | 33.5% | 34.8% |
| **Mean** | **0.1481** | **0.1447** | **33.5%** | **32.9%** |

Upsampling is slightly **worse** on average, and the top-1% difference reverses across
seeds. It is noise, not a gain. (Do not pick seed 46 because it scores 0.1514 — that is
selecting on test data.)

---

## Results — split strategy

| Split | Test rows | Test fraud rate | Burst share of test rows | Burst share of test frauds | Test PR-AUC | Non-burst PR-AUC | Top-1% | Top-5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Chronological** | 22,668 | 4.56% | 0.00% | 0% | **0.1461** | **0.1461** | 33.0% | 23.7% |
| Random | 22,667 | 9.36% | 5.06% | **54.0%** | 0.6823 | 0.1049 | 100% | 100% |
| Random, burst rows removed | 21,527 | 4.56% | 0.00% | 0% | 0.1284 | 0.1284 | 38.9% | 20.0% |

The random split is **not** a different model doing better. It is a different, easier
test set:

- 1,146 of its 2,122 test frauds (54%) are burst rows.
- The model learns "signup and purchase one second apart → fraud" and therefore gets
  100% precision in the top 1% and top 5%.
- That rule can never fire in production: the burst is a 2015 train-period artifact.
- Remove the burst and the same random split scores **0.128**, below the chronological
  **0.146**.

---

## Results — dropping the burst from *training*

The chronological test set already contains zero burst rows, so removing the burst can
only change what the model learns. We retrained the champion three ways, changing only
the training rows:

| Training treatment | Train rows | Train fraud | Valid PR-AUC | Test PR-AUC | Top-1% | Top-5% |
|---|---:|---:|---:|---:|---:|---:|
| Keep burst (champion) | 105,778 | 11.42% | **0.1392** | **0.1461** | 33.0% | 23.7% |
| Drop burst rows | 98,178 | 4.56% | 0.1344 | 0.1404 | 28.6% | 24.0% |
| Downweight burst ×0.1 | 105,778 | 11.42% | 0.1373 | 0.1478 | 33.5% | 24.4% |

Dropping the burst **lowers** test PR-AUC by 0.006 because it deletes 53.7% of all fraud
labels. Downweighting gains +0.0017 on test but loses −0.0019 on validation — inside the
seed noise measured above, so it would not be selected honestly. Keeping the burst wins.

---

## Results — burst removed **and** rebalanced, under both splits

The combination "delete the burst, rebalance, and use a random split" is worse than
either change alone. Same champion model, same 19 features; the burst is removed from
the whole frame before splitting/resampling.

| Split | Sampling | Valid PR-AUC | Test PR-AUC | Top-1% | Top-5% |
|---|---|---:|---:|---:|---:|
| All rows, chronological (champion) | class weights | **0.1392** | **0.1461** | 33.0% | 23.7% |
| Burst removed, chronological | none | 0.1344 | 0.1404 | 28.2% | 23.8% |
| Burst removed, chronological | down 1:1 | 0.1176 | 0.1366 | 24.2% | 23.7% |
| Burst removed, chronological | down 2:1 | 0.1272 | 0.1360 | 25.6% | 23.0% |
| Burst removed, chronological | up 1:1 | 0.1333 | 0.1392 | 29.1% | 22.8% |
| Burst removed, random | none | 0.1047 | 0.1284 | 38.9% | 20.0% |
| Burst removed, random | down 1:1 | 0.0933 | 0.1002 | 23.6% | 19.9% |
| Burst removed, random | down 2:1 | 0.0977 | 0.1101 | 26.9% | 19.9% |
| Burst removed, random | up 1:1 | 0.1141 | 0.1238 | 38.0% | 20.2% |

Findings:

- **Random is worse even with the burst gone** (`0.100–0.128` vs `0.136–0.140`
  chronological). "There is no burst, therefore random is fine" is empirically false.
- **Rebalancing does not rescue it.** Downsampling loses data at every setting;
  upsampling is the best alternative but still does not beat doing nothing
  (`0.1392` vs `0.1404` on the clean chronological split).
- The random burst-free run's 38.9% top-1% is 84 frauds out of 216 flagged, versus 75
  for the champion — a 9-order difference that comes with worse PR-AUC and worse top-5%
  (20.0% vs 23.7%). It is not a better model.
- Why random is worse: with the burst gone, the remaining signal is dominated by
  `users_per_device` / `users_per_ip`, which **accumulate over time**. A random test
  includes early rows with sparse history, while production always scores with
  accumulated history.

---

## What this means

1. **Resampling adds no information.** Downsampling throws away 65–77% of the training
   rows and loses ~0.006–0.009 PR-AUC. Upsampling duplicates frauds and is a wash
   (0.143–0.146 across seeds). The champion already uses `class_weight="balanced"`, and
   the decision threshold is re-selected on validation, so changing the class ratio
   mostly moves calibration — which we already correct for.
2. **Random split inflates the headline through the burst.** The jump from 0.146 to 0.682
   is almost entirely the one-second burst being spread into train, validation and test.
   The test fraud rate also moves from 4.56% to 9.36%, so the random split is not even
   answering the same question.
3. **On the production-like cohort, chronological wins.** Random-held-out non-burst
   PR-AUC is 0.105 (burst-trained) or 0.128 (burst removed), versus 0.1461 chronological.
   The random-without-burst model is competitive at the very top 1% (38.9% vs 33.0%,
   within seed noise) but worse overall and at 5% (20.0% vs 23.7%). Removing the burst
   and rebalancing does not change the ordering: the best clean run is burst-free
   chronological + upsample at 0.1392, still below the champion.
4. **Chronological does not mean "only old data".** It trains on 70% of history and tests
   on the most recent 15% — the closest available simulation of scoring tomorrow's
   orders. It is also the split the point-in-time feature design was built for.

---

## Recommendation

- **Keep the chronological split** for the headline result and for model selection.
- **Do not add resampling** to the champion; it does not improve ranking and downsampling
  loses data.
- **Do not delete burst rows from `features.csv`** (frozen at 151,112 rows). If a clean
  robustness number is needed, report **burst-free chronological + upsample = 0.1392** as
  a secondary column, not the headline.
- If the course wants a random-holdout number, report it **with the burst share and the
  non-burst PR-AUC**, for example:
  > Random holdout PR-AUC 0.68, but 54% of test frauds are the one-second burst; on
  > non-burst orders it is 0.10. The chronological estimate is 0.146.
- No change to `models/`, `features.csv`, or Contracts C1–C8.

---

## Reproduce

```bash
python scripts/11_imbalance_split_study.py
```

The script writes `data/processed/imbalance_split_study.csv` (git-ignored) and prints
the tables above. It covers the `chronological_noburst` and `random_noburst` plans used
in the combined table. The five-seed check is a separate run of the same functions with
`seed` set to 42–46.
