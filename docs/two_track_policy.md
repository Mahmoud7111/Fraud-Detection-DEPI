# Two-Track Decision Policy

**Status:** measured on the frozen chronological test set, champion unchanged.
**Question:** should new-device orders go to step-up verification instead of receiving a model score?
**Verdict:** it does **not** cover more fraud at the same number of interventions. It is a **cost play** that only pays off if step-up is both effective and cheaper than a manual review — and neither of those is measurable in this dataset.

---

## 1. The rule

```
if users_per_device >= 2:        # device has history
    risk_score >= threshold  -> review
    risk_score <  threshold  -> auto_approve
else:                             # first sighting, model has no history
    purchase_value >= cutoff -> step_up
    purchase_value <  cutoff -> approve_new_device
```

- `threshold` = `0.5113581844493569` from `models/threshold.json`.
- `cutoff` is optional. Without it, every new device goes to step-up.
- `step_up` is a **label**, not an integration. Stage A has no 3DS/OTP provider, so no verification outcome is recorded or fed back.
- Implemented in `src/decision_policy.py` (`assign_decisions`, `summarise_decisions`), reproduced by `scripts/15_two_track_policy.py`. Nothing in `src/scoring.py`, the champion, or Contracts C1–C8 changes.

## 2. Why the rule exists

The champion ranks orders well only when the device has history:

| Cohort | Test orders | Frauds | Fraud rate | PR-AUC |
|---|---:|---:|---:|---:|
| Known device (`users_per_device >= 2`) | 1,593 | 365 | 22.91% | **0.2760** |
| New device (`users_per_device == 1`) | 21,075 | 669 | 3.17% | **0.0353** |

At `0.511358` the model flags **1,560 orders, all of them known-device**. Zero new-device orders reach the threshold. So the current queue is already, accidentally, the shared-device cohort — the policy makes that explicit instead of implicit.

## 3. Decision mix at the champion threshold

**All new devices → step-up**

| Decision | Orders | Share | Frauds | Fraud rate | Share of frauds |
|---|---:|---:|---:|---:|---:|
| review | 1,560 | 6.9% | 355 | 22.76% | 34.3% |
| step_up | 21,075 | 93.0% | 669 | 3.17% | 64.7% |
| auto_approve | 33 | 0.1% | 10 | 30.30% | 1.0% |

93% of orders to verification is not operable. The cutoff variants show the cost/coverage dial:

**New devices ≥ $49 → step-up (top 25% by value)**

| Decision | Orders | Share | Frauds | Share of frauds |
|---|---:|---:|---:|---:|
| review | 1,560 | 6.9% | 355 | 34.3% |
| step_up | 5,271 | 23.3% | 179 | 17.3% |
| approve_new_device | 15,804 | 69.7% | 490 | 47.4% |
| auto_approve | 33 | 0.1% | 10 | 1.0% |

**New devices ≥ $62 → step-up (top 10% by value)**

| Decision | Orders | Share | Frauds | Share of frauds |
|---|---:|---:|---:|---:|
| review | 1,560 | 6.9% | 355 | 34.3% |
| step_up | 2,254 | 9.9% | 75 | 7.3% |
| approve_new_device | 18,821 | 83.0% | 594 | 57.4% |
| auto_approve | 33 | 0.1% | 10 | 1.0% |

`purchase_value` does **not** predict fraud here (new-device fraud rate is 3.10–3.40% across every value band). The cutoff is a budget decision, not a risk decision.

## 4. The fair test: equal intervention volume

The only meaningful comparison is "same number of orders taken up by a control". Model-only ranks every order by score; two-track takes all known-device orders in score order, then new devices in value order.

| Interventions | Share of orders | Model only | Two-track | Delta |
|---:|---:|---:|---:|---:|
| 227 | 1.0% | 75 | 75 | 0 |
| 454 | 2.0% | 125 | 125 | 0 |
| 1,134 | 5.0% | 269 | 269 | 0 |
| 1,565 | 6.9% | 357 | 357 | 0 |
| 2,267 | 10.0% | 394 | 385 | **−9** |
| 3,809 | 16.8% | 453 | 438 | **−15** |
| 6,824 | 30.1% | 552 | 543 | **−9** |

Up to ~6.9% of orders (the champion queue) the two policies are **identical** — because the model already flags only known-device orders. Beyond that, model-only is **equal or slightly better**: routing the next intervention slot to a high-value new device is worth less than routing it to the next-highest-scoring order.

**So the policy cannot be justified as an accuracy improvement. It is not one.**

Note also: a rule with **no model at all** ("review every known-device order") covers the same 365 frauds using 1,593 interventions. That is the honest way to read the known-device cohort — the model adds targeting inside it (0.276 PR-AUC vs 22.91% base), not discovery.

## 5. When it is worth doing: break-even cost

The policy trades a **manual review** for a **step-up check**. Step-up catch rate is unknown here, so report it across 25/50/100%. `break_even_cost_ratio` = how much a step-up check must cost relative to a manual review for the policy to be cheaper while covering the same number of frauds.

| Step-up cohort | Checks | Frauds touched | Catch | Frauds covered | Coverage | Model-only interventions | Break-even ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| all new devices | 21,075 | 669 | 25% | 522.2 | 50.5% | 5,961 | **0.21** |
| all new devices | 21,075 | 669 | 50% | 689.5 | 66.7% | 11,408 | **0.47** |
| all new devices | 21,075 | 669 | 100% | 1,024.0 | 99.0% | 22,145 | **0.98** |
| new ≥ $49 | 5,271 | 179 | 25% | 399.8 | 38.7% | 2,476 | **0.17** |
| new ≥ $49 | 5,271 | 179 | 50% | 444.5 | 43.0% | 3,697 | **0.41** |
| new ≥ $49 | 5,271 | 179 | 100% | 534.0 | 51.6% | 6,203 | **0.88** |
| new ≥ $62 | 2,254 | 75 | 25% | 373.8 | 36.1% | 1,823 | **0.12** |
| new ≥ $62 | 2,254 | 75 | 50% | 392.5 | 38.0% | 2,239 | **0.30** |
| new ≥ $62 | 2,254 | 75 | 100% | 430.0 | 41.6% | 3,354 | **0.80** |

Reading it:

- To cover ~50% of frauds, step-up must cost **≤ 0.21–0.47×** a manual review. Plausible for an automated 3DS challenge; not for a human call.
- To cover ~99% of frauds the ratio is **0.98** — i.e. step-up must be essentially free. That is the "verify every new device" plan, and it is a policy decision with a customer-experience cost that this dataset cannot price.
- Every ratio assumes step-up is **not** free of false positives. A 3DS challenge on 93% of good orders will abandon real sales; no column in this dataset measures that.

## 6. What this does and does not prove

**Proves**

- The champion's review queue is already the known-device cohort.
- Splitting the product does not find more fraud at equal volume.
- The only lever that makes the split attractive is cost per intervention, not detection.

**Does not prove**

- That step-up catches anything. No verification outcomes exist.
- That the value cutoff is sensible. It is arbitrary; value is not predictive here.
- That real merchant traffic looks like this. 93% new devices is a property of a one-transaction-per-user Kaggle file, not of a live store.

## 7. Recommendation

1. **Keep the model-only queue as the production default.** It is never worse and needs no new integration.
2. **Present the two-track rule as product design**, in one slide: "the model targets the 7% of orders with device history; new devices need an authentication control, and here is the volume/coverage trade-off." It is a mature answer to "why is new-device PR-AUC 0.035", not a fix for it.
3. **Do not build the app integration in Stage A.** It requires a history frame the app does not supply, and a `users_per_device` output that `score_orders()` (Contract C7) does not return. That is a Dev C sign-off and a Stage B concern.
4. **Do not report the policy as a score improvement.** The equal-volume table says otherwise.
