# Instructor Answers

_Owner: Dev D (Tasks T1.4, T6.2)._

> Send questions from Section 12 of the master plan with the real data profile
> (from T1.2). Record answers here as soon as they are received.
>
> **Status:** draft prepared 2026-11-28 — **not sent yet** (T1.4 open). Paste the draft below into the course channel/email, then record the send date and answers in the table.

---

## Questions sent

| # | Question | Date sent | Answer | Date answered |
|---|---|---|---|---|
| 1 | The dataset has no missing values; its mess is in formats (float IPs, string timestamps, shared devices). Does that satisfy "raw and messy", given that the API and scraped sources add real quality problems? | — | — | — |
| 2 | If an external source (such as CPI) adds little to the model after we test it, is the work still valid for the three-source requirement? | — | — | — |
| 3 | Which deployment is required: a simple app plus dashboard, or may we build the merchant website with accounts as the deployed application? | — | — | — |
| 4 | When will Course 9 cover modeling, and how much time will remain for evaluation and deployment? | — | — | — |

---

## Email draft — ready to send (T1.4)

**Subject:** DEPI fraud-screening capstone — four scope questions with our data profile

> Dear [Instructor],
>
> We are building the DEPI fraud-screening capstone on the Kaggle `Fraud_Data.csv` e-commerce dataset (151,112 transactions, 9.36% fraud, 2015-01-01 → 2015-12-16), enriched with an ip-api.com country lookup (143,510 unique IPs, 85.7% resolved) and a Wikipedia Corruption Perceptions Index scrape (182 countries, 94.7% matched). We have four scope questions:
>
> 1. The dataset has no missing values; its "mess" is in formats (float IPs, string timestamps, shared devices) plus real quality problems from the API and scrape (14.3% lookup failures, 15.2% unmatched CPI). Does that satisfy the "raw and messy" requirement?
> 2. If an external source (CPI) adds little to the model after ablation, is the three-source work still valid? Our current T5.3 ablation shows the IP/CPI groups add only ~0.006 PR-AUC, while the point-in-time device/IP counts add ~0.091.
> 3. Which deployment is required: a simple app plus dashboard, or may we build the merchant website with accounts as the deployed application?
> 4. When will Course 9 cover modeling, and how much time will remain for evaluation and deployment?
>
> Our Stage A plan is a chronological 70/15/15 split, PR-AUC / top-k evaluation, and a simple app with no accounts. We will not start the accounts-based website (Stage B) without your confirmation.
>
> Thank you,
> [Team]

**Send checklist:** attach or paste the data-profile table below; record the date in the "Questions sent" table; when answers arrive, fill the "Answer" and "Date answered" columns and resolve D2/D7 in the decisions table.

---

## Decisions resolved by answers

| Decision | Resolved? | Resolution |
|---|---|---|
| D2 — Is the website (with accounts) acceptable? | ❌ Pending | _(fill in after Q3 is answered)_ |
| D7 — Modeling gate date | ❌ Pending | _(fill in after Q4 is answered)_ |

---

## Data profile attached to questions

_(Paste the key numbers from `notebooks/01_profile_A.ipynb` here before sending.)_

| Metric | Value |
|---|---|
| Total rows | 151,112 |
| Total columns | 11 |
| Fraud rate | 9.36% (14,151 fraud / 136,961 legitimate) |
| Date range | 2015-01-01 → 2015-12-16 |
| Missing values | 0 (and 0 exact duplicates) |
| Unique IPs | 143,510 after canonical truncation (143,512 distinct raw float values) |
| Devices shared by >1 user | 6,175 (max 20 users on one device) |
| IP address type | float **with fractional parts** — 151,111 / 151,112 rows; truncated to int64 by `src/common/ips.py` (C2) |
