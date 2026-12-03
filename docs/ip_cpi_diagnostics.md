# IP / CPI Merge Diagnostics

_Owner: Dev A (instructor follow-up). Branch: `Test_new`. Date: 2026-12-03._

> **Status: read-only diagnosis.** Nothing here changes `features.csv`, the champion,
> `models/`, or Contracts C1–C8.

> **Bottom line:** the IP and CPI joins are correct. The low new-device PR-AUC is **not**
> a merge bug. The real cause is structural: the dataset's `ip_address` values are
> uniformly random 32-bit integers, so any geolocation of them — the ip-api lookup or
> the static Kaggle file — is arbitrary relative to fraud. Country, CPI, proxy and
> hosting therefore carry no signal, and removing them does not improve the model.

---

## Why this was checked

A plausible explanation for the weak new-device cohort was that the external data
(ip-api geolocation and the Transparency International CPI) was joined incorrectly, and
that this noise was "poisoning" the fraud signal. This document tests that hypothesis
directly.

## What a broken merge would look like

| Failure mode | Test | Observed |
|---|---|---|
| Duplicate join keys → row blow-up | `merge_ip()` asserts row count is unchanged | Passes; 151,112 in, 151,112 out |
| Wrong key (endianness / off-by-one) | country should be near-random vs the static file | 88.92% agreement after aliases — not chance |
| Failed lookups silently become a country | `country` null among `lookup_status == "success"` | 0.00% null |
| CPI joined on the wrong names | CPI match rate among resolved IPs | 98.81% |
| External features poison the model | Train without them and compare | Removing them is slightly **worse** |

None of the failure modes is present.

---

## 1. Coverage

| Item | Value |
|---|---:|
| Rows | 151,112 |
| ip-api success | 85.80% |
| Country present when lookup succeeded | 100.00% |
| CPI matched (all rows) | 84.78% |
| CPI matched when lookup succeeded | 98.81% |
| Proxy rate | 0.52% |
| Hosting rate | 9.14% |
| CPI year in `cpi.csv` | **2026** (not 2015) |

The 14.2% lookup failures are reserved/multicast addresses (next section), not a join
problem: they fail in the input data and correctly become `ip_lookup_ok = 0`. Every one of
the 20,535 failed lookups is a **reserved range (19,921)** or **private range (614)**;
there are zero rate-limit, timeout or invalid-query failures, so the collector completed
the job.

## 2. ip-api vs the static Kaggle range file

`IpAddress_to_Country.csv` (the file shipped with the dataset) was used as an independent
check on the API.

| Metric | Value |
|---|---:|
| Static range coverage | 85.46% |
| Comparable rows | 129,146 |
| Agreement after country-name aliases | **88.92%** |
| Residual disagreements | 11.08% |

Top residual disagreements (API → static):

| API | Static | Rows |
|---|---|---:|
| Canada | United States | 1,318 |
| United Kingdom | United States | 790 |
| Japan | United States | 525 |
| United States | Canada | 519 |
| Germany | United States | 464 |
| India | United States | 330 |
| Ireland | United States | 315 |
| China | Japan | 305 |

These are borderline assignments where the two databases disagree, plus naming variants
(`South Korea` / `Korea Republic of`, `The Netherlands` / `Netherlands`, `Russia` /
`Russian Federation`, `Türkiye` / `Turkey`). Country-level agreement in the high 80s to
low 90s is normal for two independent geolocation databases, so this is not a pipeline
error. The float→int conversion is also not an issue: **floor and round give the same
country for 100.00% of rows**.

## 3. The IPs are synthetic random integers

This is the decisive finding. The first octet of `ip_address` is uniform across 0–255:

| First octet | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Share | 0.42% | 0.43% | 0.41% | 0.40% | 0.38% | 0.39% | 0.40% | 0.41% | 0.38% | 0.37% |

| Check | Observed | Uniform-random 32-bit |
|---|---:|---:|
| Octets 224–255 (multicast/reserved) | **12.83%** | 12.50% |
| Public unicast 1–223 | **86.75%** | 87.11% |
| ip-api success | 85.80% | ≈ public-unicast share |

Real e-commerce traffic is not 12.8% multicast. The generator drew IPs uniformly from the
whole 32-bit space. Geolocating a random integer returns an arbitrary country, so
`country`, `cpi_score`, `proxy` and `hosting` are noise **by construction**, not because
the merge is wrong.

## 4. No country or CPI signal in the new-device cohort

New-device test cohort: **21,075 rows, 669 frauds, 3.17%**.

- Country vs fraud: chi-square over 38 countries with n ≥ 50, **p = 0.555**.
- CPI quintile fraud rates: **2.97% / 3.54% / 3.39% / 3.08%** — flat.
- Univariate AUC: `cpi_score` **0.5009**, `is_proxy` **0.4981**, `is_hosting` **0.4983**,
  `users_per_ip` **0.5000**. The largest deviations in the whole cohort are
  `browser_chrome` 0.5198 and `age` 0.4806, both negligible.

## 5. Ablation: do the 5 external features help, hurt, or do nothing?

Test set, champion HGB:

| Feature set | All PR-AUC | All ROC | New-device PR-AUC | New-device ROC |
|---|---:|---:|---:|---:|
| Full 19 | **0.1461** | 0.6611 | **0.0353** | 0.5205 |
| Internal 14 (no IP/CPI) | 0.1402 | 0.6576 | 0.0345 | 0.5146 |
| External 5 only | 0.0463 | 0.5038 | 0.0326 | 0.5100 |
| Device + IP counts only | 0.1107 | 0.6481 | 0.0317 | 0.5000 |

Five-seed check (test mean ± std):

| Feature set | All PR-AUC | New-device PR-AUC |
|---|---:|---:|
| Full 19 | 0.1481 ± 0.0020 | 0.0359 ± 0.0016 |
| Internal 14 | 0.1468 ± 0.0039 | 0.0351 ± 0.0008 |

Removing the external block is **slightly worse**, not better, and the difference is
within one seed standard deviation. The external data is neutral-to-marginally-positive.
It is not poisoning the model.

---

## Minor data-quality issues found (real, but not the cause)

1. **CPI is the 2026 score**, while the transactions are 2015. Using a future country-level
   score as a static risk proxy is a documented limitation; it should be labelled as such.
2. **The country map covers 133 of 204 API countries.** The 71 unmapped countries account
   for only **0.60%** of resolved rows, but the map also names five CPI targets that do not
   exist verbatim in `cpi.csv`: `Antigua and Barbuda`, `Czechia` (CPI uses `Czech Republic`),
   `Macao`, `Palestine`, `Türkiye` (CPI uses `Turkey`).
3. **14.2% of IPs fail lookup** because they are reserved/multicast. They correctly get
   `ip_lookup_ok = 0` and `cpi_score = NaN`; this is missing data, not a wrong mapping.
4. **`IpAddress_to_Country.csv` disagrees with ip-api on 11%** of comparable rows, mostly
   US/Canada/UK/Japan boundary assignments. If one source of truth is needed, keep ip-api
   and disclose the static comparison.

Fixing (2) and (3) would raise `cpi_matched` from 98.8% to ~99.99% of resolved rows. Given
the ablation, the expected PR-AUC change is **≈0.000**.

---

## Why the score still caps at 0.146

| Structure | Value |
|---|---:|
| Rows / unique `user_id` | 151,112 / **151,112** (exactly one transaction per user) |
| Unique devices | 137,956 |
| Devices appearing once | **95.52%** |
| Unique IPs | 143,510 |
| IPs appearing once | **99.47%** |
| Test rows on shared devices (`users_per_device ≥ 2`) | 1,593 (7.0%), fraud 22.91% |
| Test rows on new devices | 21,075 (93.0%), fraud 3.17% |

There is no customer history to learn from (one order per user), and 95.5% of devices are
seen once. The only real signal is device/IP sharing, which the two count features already
capture; that is why the shared-device cohort scores 0.2760 and the new-device cohort
scores 0.0353.

---

## What would actually move it

These fields do not exist in `Fraud_Data.csv`. They require a real merchant or PSP feed
(Stage B), not more modelling on the Kaggle columns.

| Signal | Why it separates new-device fraud |
|---|---|
| Card BIN, issuer country, card type | Stolen vs genuine cards; issuer risk |
| 3DS / AVS / CVV result | Authentication outcome at order time |
| Email age, domain, disposable flag | Account farms and throwaway identities |
| Device fingerprint, emulator/root flags | Identifies the device behind a "new" ID |
| Billing / shipping / IP mismatch | Drop-forward and reshipping fraud |
| Login history, failed logins, password resets | Account takeover |
| Phone / address verification | Identity confidence |
| Chargeback labels with lag | Cleaner, delayed target |
| Prior orders, refunds, disputes per customer | Behavioural baseline |

Within Stage A, the honest levers are exhausted: resampling, random splits, burst
handling, 47 model configurations, 5-seed checks, feature interactions, time decay,
regime models, IsolationForest and ensembles all failed to beat **0.1461** on validation.
See `docs/imbalance_split_study.md` and `docs/improvement_search.md`.

---

## Recommendation

- **Keep the champion and the 19 frozen features.** The external block is not broken and is
  marginally useful; do not rewrite `features.csv`.
- If the team wants a data-quality cleanup, complete the country map and label CPI as a
  2026 proxy — but expect **no score change**.
- Report the new-device ceiling honestly. A higher number requires new data, not a better
  merge.

---

## Reproduce

```bash
python scripts/14_ip_cpi_diagnostics.py
```

The script is read-only and prints every table above.
