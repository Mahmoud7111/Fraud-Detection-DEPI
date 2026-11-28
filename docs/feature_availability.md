# Feature Availability Matrix

_Owners: Dev C and Dev E (Task T1.5)._

> **Purpose:** for every candidate feature, mark whether a real merchant
> can supply it at checkout, whether we can calculate it from what a
> merchant can supply, or whether it only exists in the historical dataset.
>
> This determines which features can be used in the live scoring app (Stage A)
> and which must be dropped or approximated.

---

## Reference: documented order-export columns

Based on a standard e-commerce platform export (e.g. Shopify, WooCommerce).
Real customer data was not used — this is based on published documentation only.

Typical fields a merchant export contains:
`order_id, created_at, customer_email, billing_name, billing_address, shipping_address, total_price, payment_method, ip_address, browser_user_agent, device_type, referrer_url`

---

## Matrix

| Feature | Available from merchant export? | Calculable at checkout? | Historical dataset only? | Notes |
|---|---|---|---|---|
| `purchase_value` | ✅ | ✅ | — | Direct from order |
| `hour_of_day` | ✅ | ✅ | — | Derived from order timestamp |
| `day_of_week` | ✅ | ✅ | — | Derived from order timestamp |
| `age` | ⚠️ Partial | — | — | Requires date of birth field; not always present |
| `sex_male` | ⚠️ Partial | — | — | Not reliably in modern exports |
| `source_*` | ⚠️ Partial | — | — | Referrer URL can be proxied |
| `browser_*` | ✅ | ✅ | — | From user-agent string |
| `ip_address` | ✅ | ✅ | — | Most platforms log it |
| `is_proxy` | ✅ | ✅ | — | Via live IP lookup (see D6) |
| `is_hosting` | ✅ | ✅ | — | Via live IP lookup |
| `ip_lookup_ok` | ✅ | ✅ | — | 1 if lookup succeeded |
| `cpi_score` | ✅ | ✅ | — | Via country from IP lookup + stored CPI table |
| `cpi_matched` | ✅ | ✅ | — | 1 if CPI match succeeded |
| `seconds_since_signup` | ⚠️ Partial | — | — | Requires signup timestamp in export; not always present |
| `users_per_device` | ❌ | — | ✅ | Needs historical transaction DB; not in a standard export |
| `users_per_ip` | ❌ | — | ✅ | Same — needs historical DB |

---

## Decision (D6) — resolved for Stage A

**Live IP lookup at scoring time?** **No.** `score_orders()` does not call ip-api while scoring. It joins the saved C2/C3 tables (`data/interim/ip_lookup.csv`, `country_name_map.csv`, `cpi.csv`). An IP that is not in the saved table degrades exactly like an offline lookup failure: `ip_lookup_ok = 0`, `is_proxy = 0`, `is_hosting = 0`, `cpi_score = NaN`, `cpi_matched = 0`.

This keeps scoring deterministic, offline, and reproducible. A future production deployment can swap in a fresh IP lookup without changing the feature contract, but that is a Stage B decision.

---

## Impact on model

The T5.3 ablation (validation split) quantifies the cost of dropping these groups:

| Removed group | Validation PR-AUC | Change vs full |
|---|---|---|
| none (full, 19 features) | 0.1392 | — |
| IP intelligence (3) | 0.1374 | −0.0019 |
| CPI (2) | 0.1363 | −0.0030 |
| IP + CPI (5) | 0.1331 | −0.0062 |
| point-in-time counts (2) | 0.0485 | −0.0907 |
| checkout-only (12) | 0.0473 | −0.0920 |

The external IP/CPI sources add a small but positive signal. The point-in-time counts are what make the model work; without a transaction history the honest expectation is checkout-only performance, not the full-mode number. Full table and interpretation in `docs/model_card.md`.

---

## How live scoring actually fills these features (implemented, T5.7)

`src/scoring.py::score_orders()` builds the 19 features from raw order fields
with the same code as the offline pipeline (`build_features()`), so the matrix
above is implemented, not just planned:

| feature group | live source | fallback when unavailable |
|---|---|---|
| temporal, demographics, dummies | parsed from the uploaded row | error row if the times cannot be parsed |
| `ip_lookup_ok`, `is_proxy`, `is_hosting`, country | saved C2 table (`data/interim/ip_lookup.csv`) | flags 0 — identical to the 14.2% of offline rows whose lookup failed |
| `cpi_score`, `cpi_matched` | saved C3 chain (country-name map + CPI table) | NaN / 0 — identical to the offline 15.2% unmatched |
| `users_per_device`, `users_per_ip` | the app passes `history` (earlier transactions in the merged schema); the expanding window runs over history + batch | batch-only counts: an unseen device/IP counts 1 (its own user), the documented first-sighting value |

The parity test (`tests/test_scoring_parity.py`) proves the online scores
match the offline pipeline on the same rows. It runs against the saved
`models/fraud_pipeline.joblib` and passes in the current suite. No live API
call happens at scoring time (D6 is resolved above).

---

## Final Stage A decision (2026-11-28)

The matrix above is the feasibility analysis; this section records how Stage A actually resolves it.

| Question | Stage A decision |
|---|---|
| Which features does the saved model use? | All 19 in `docs/features.md` (full mode). The checkout-only 12-feature model is an ablation, not the deployed model. |
| Live IP lookup at scoring time (D6)? | **No live API call.** `score_orders()` joins the saved C2/C3 tables. An IP not in the table degrades exactly like an offline lookup failure (flags 0, `cpi_score` NaN). |
| Can a merchant supply `users_per_device` / `users_per_ip`? | Only with history. `score_orders(orders, history=...)` runs the same expanding window over history + batch. Without history, each unseen device/IP counts 1 (the documented first-sighting value). |
| What if the merchant export lacks `signup_time`, `age`, `sex`, `source`? | The current Stage A scoring contract still requires them (`app/validation.py`). A real export that lacks them is a **feasibility gap**, not a silent default: the app reports the missing column in the preview. Closing the gap would require a retrained reduced model, which is out of Stage A scope. |
| Is the raw IP passed to the model? | No. The IP is used only to join the saved lookup; the model receives derived flags and CPI. |

**Team input needed (C + E):** confirm the ⚠️/❌ rows against the actual merchant export used in the demo, and confirm that the demo batch carries `signup_time`, `age`, `sex`, `source`, `browser`, `device_id`, `user_id`, and `ip_address`. `app/sample_batch.csv` is the reference.

**Consequence for the report:** the honest production claim is that the model needs a transaction history for its strongest features. A merchant without that history should expect checkout-only performance (validation PR-AUC ~0.047 vs ~0.139 full), per the T5.3 ablation in `docs/model_card.md`.
