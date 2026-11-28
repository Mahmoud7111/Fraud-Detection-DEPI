# Evaluation Plan

_Owner: Dev D (Task T4.7). Agreed by all before Phase 5 starts (Gate G1)._
_Last updated: 2026-11-28 — reconciled with the saved Stage A model and the T5.3 ablation._

---

## Business objective

A merchant reviews orders before shipping. Review capacity is limited (e.g. 50–100 orders per day). The model ranks orders by risk so that the highest-risk ones are reviewed first. The key question is: **how many real frauds sit in the top-k ranked orders?**

---

## Primary metrics

| Metric | Why |
|---|---|
| **PR-AUC** (precision-recall area under curve) | The dataset is imbalanced; PR-AUC is more informative than ROC-AUC in this regime. Used to select the best model. |
| **ROC-AUC** | Secondary; easier to explain to stakeholders. |
| **Frauds in top k** (k = 10, 50, 100) | Counts confirmed frauds among the top-ranked orders in each evaluation split. The score ranking determines the top k independently of the threshold. |
| **Precision and recall at threshold** | Shows the trade-off the merchant accepts. |
| **F1 at threshold** | Harmonic mean; useful for a single headline number. |
| **Flagged share** | What fraction of orders go to review? Controls reviewer workload. |

Accuracy is **not** a primary metric (misleading with class imbalance).

### Cohort reporting (data audit R1)

Every headline metric is reported twice: **(a) all rows** and **(b) the ex-burst cohort** (the January-2015 instant-purchase rows excluded). The burst is 7,600 rows, 100% fraud, 53.7% of all labelled fraud, and train-only; it cannot occur at scoring time. Use `src/diagnostics.py` (`instant_purchase_flag`, `cohort_report`). The burst flag is **never** a model feature and is **not** in `features.csv` (Contract C5).

---

## Model selection

- **Primary criterion:** validation PR-AUC (average precision). The highest value wins.
- **Secondary criteria:** ROC-AUC, F1, precision, recall at the operating threshold, flagged share, and frauds in top-k.
- All candidates use the same chronological train/valid split, the shared `fit_experiment()` harness in `src/modeling/pipeline.py`, and the same `evaluate()` function in `src/evaluation.py`. Every run is logged to the `fraud-detection` MLflow experiment.
- The majority-class baseline uses the full training split. Logistic regression compares three regularization strengths. SVM uses a stratified sample of up to 5,000 training rows with seed 42.
- **Selected Stage A model:** `hgb_lr0.05_l15_leaf50` (full 19-feature mode), validation PR-AUC **0.1392** vs baseline **0.0459** (~3.03×). Details in `docs/model_card.md`.

---

## Threshold selection (Decision D8)

- The threshold is chosen on **validation data only**. The test set is not seen until T5.5.
- The training command chooses the validation threshold with the highest F1. If thresholds tie on F1, it uses the higher threshold so fewer orders go to review.
- To limit review volume, pass `--max-flagged-share` to the training script. For example, `--max-flagged-share 0.05` caps the validation review queue at 5%. The share flagged on the test set may differ.
- **Saved Stage A threshold:** `0.511358` (`models/threshold.json`, set 2026-11-28) with no cap, i.e. maximum validation F1. The resulting validation flagged share was 5.43%; the test flagged share was 6.88%.
- Document the chosen target and rationale in `docs/model_card.md`.

---

## Comparison protocol

All model families (T5.2) must use:
- the same 19 engineered features from `features.csv` and the same validation split;
- the shared training harness in `src/modeling/pipeline.py`;
- the same `evaluate()` function from `src/evaluation.py`;
- MLflow to log every run so they appear in one comparison table.

The checkout-only (12-feature) configuration is a comparison and ablation mode, not the saved Stage A model.

---

## Ablation protocol (T5.3)

The dedicated ablation holds the champion fixed and removes one feature group at a time, so the effect of each external source is isolated:

| Group | Columns |
|---|---|
| IP intelligence | `ip_lookup_ok`, `is_proxy`, `is_hosting` |
| Country risk | `cpi_score`, `cpi_matched` |
| Point-in-time counts | `users_per_device`, `users_per_ip` |
| Checkout-only | all of the above removed (12 features) |

- **Validation split only.** The test split is reserved for T5.5.
- Reproduce with `python scripts/06_ablation.py`; every configuration is logged as `ablation_<configuration>`.
- **Decision D5:** keep the IP and CPI groups (small but positive: −0.0019 and −0.0030 PR-AUC when removed, −0.0062 when both are removed). The point-in-time counts are essential: removing them collapses validation PR-AUC to 0.0485, essentially the baseline. Full table in `docs/model_card.md`.

---

## Test-set protocol (T5.5)

- **One look only**, after the model and threshold are fixed on validation.
- Report the full C8 metric set, the confusion matrix, and top-k counts.
- Current held-out results (threshold `0.511358`): PR-AUC **0.1461**, ROC-AUC **0.6611**, precision **0.2276**, recall **0.3433**, F1 **0.2737**, flagged share **6.88%**, TP/FP/TN/FN **355 / 1,205 / 20,429 / 679**, frauds in top 10/50/100 = **3 / 17 / 34**.

---

## Limitations to report

- The training data consists of historical purchases (~2015). Performance on current data is unknown.
- The saved Stage A model uses all 19 engineered features, including the point-in-time `users_per_device` / `users_per_ip` counts. Those counts need a history table at scoring time; without it, `score_orders()` uses first-sighting values (1).
- `is_proxy`, `is_hosting` and `cpi_score` are a November-2026 snapshot applied to 2015 orders (anachronism). This is not target leakage, but it caps external validity.
- The January-2015 burst must be reported as a cohort, not hidden and not used as a feature.
- The threshold was chosen for this dataset's fraud rate. A merchant with a different fraud rate would need to recalibrate.
