# Data Sources

_Owners: Dev A (file owner; primary dataset, IP section, and CPI section), Dev B (T2.3 comparison + review). Updated via PR after each collection step._

---

## 1. Primary transaction data

| Field | Value |
|---|---|
| **Dataset** | Fraud E-Commerce dataset |
| **URL** | https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce |
| **File** | `data/raw/Fraud_Data.csv` |
| **Downloaded** | Before 2026-11-17 (exact date not recorded) |
| **Rows** | 151,112 |
| **Target column** | `class` (1 = fraud, 0 = legitimate; 14,151 fraud / 136,961 legitimate = 9.36%) |
| **Date range** | 2015-01-01 00:00:44 → 2015-12-16 02:56:05 UTC |
| **Missing values / duplicates** | 0 / 0 |
| **Known issues** | Float IP addresses **with fractional parts** (truncated to int64 — see cleaning log #8), string timestamps, shared devices. See cleaning_log.md. |

Companion file from the same download: `data/raw/IpAddress_to_Country.csv` (static IP–country mapping). Comparison with the live API is documented in T2.3.

---

## 2. IP geolocation — ip-api.com

| Field | Value |
|---|---|
| **API** | ip-api.com batch endpoint |
| **URL** | http://ip-api.com/batch |
| **Tier** | Free, non-commercial, HTTP only |
| **Rate limit** | 15 batch requests/min, 100 IPs/batch |
| **Output** | `data/interim/ip_lookup.csv` (Contract C2) |
| **Collection date** | 2026-11-17 |
| **Total unique IPs** | 143,510 after canonical float→int truncation (143,512 distinct raw float values) |
| **Unique IPs resolved** | 122,975 / 143,510 (85.7%) |
| **Transaction rows with a country** | 129,651 / 151,112 (85.8%) |
| **Failures** | 20,535 unique IPs (14.3%) — IPs from 2015 that no longer resolve or are private/reserved ranges |
| **Proxy IPs found** | 736 (0.6% of successes) |
| **Hosting/datacenter IPs** | 13,207 (10.7% of successes) — strong fraud signal |
| **Top countries** | United States (50,031), China (12,068), Japan (6,920), UK (4,418), Germany (4,225) |
| **Known limitations** | IPs are from ~2015; current geolocation may differ. Raw values carry fractional parts and are truncated before lookup. Free tier is non-commercial only. |

### Static IP-country comparison (T2.3)

**Question:** does the companion `data/raw/IpAddress_to_Country.csv` agree with the live ip-api results used by the pipeline?

**Method (reproducible):**
- **Sample:** 5,000 IPs drawn with `random_state=42` from the 122,975 unique IPs whose API lookup succeeded.
- **Lookup:** the static file is an inclusive-range table (`lower_bound_ip_address` … `upper_bound_ip_address`, 138,846 ranges, no overlaps). Each sample IP was matched with a sorted `searchsorted` lookup plus an upper-bound check.
- **Name comparison:** twice — (a) exact, case-sensitive; (b) after NFKC normalisation, case-folding, whitespace/parenthetical/semicolon cleanup, and a small alias map for known exonyms (`Korea Republic of` → South Korea, `Russian Federation` → Russia, `Viet Nam` → Vietnam, `Czech Republic` → Czechia, `Türkiye`/`Turkey`, etc.). Alias normalisation separates *naming differences* from *actual country disagreements*.

**Results:**

| Check | Sample (5,000) | Full resolved set (122,975) |
|---|---|---|
| Static file has a range covering the IP | 99.70% (4,985) | 99.61% (122,498) |
| Exact name match (of static-matched) | 81.18% (4,047) | 81.75% (100,139) |
| **Alias-normalised match** | **89.21% (4,447)** | **89.61% (109,770)** |
| Naming variant only | 400 | 9,631 |
| Genuine different country | 538 | 12,728 |

**Naming variants (not errors):** South Korea ↔ Korea Republic of, The Netherlands ↔ Netherlands, Taiwan ↔ Taiwan; Republic of China (ROC), Russia ↔ Russian Federation, Vietnam ↔ Viet Nam, Czechia ↔ Czech Republic, Türkiye ↔ Turkey, Iran ↔ Iran (ISLAMIC Republic Of).

**Genuine disagreements:** the residual ~10.8% of static-matched sample IPs map to a different country. The largest sample pairs are Canada ↔ United States (42 + 23), United Kingdom → United States (37), and India / Japan / Germany / Sweden / Australia → United States. The static file is a fixed block table shipped with the Kaggle download; the API snapshot is dated 2026-11-17. IPv4 blocks are reassigned over time, so a 2015-era block table and an eleven-years-later API snapshot are expected to disagree on part of the address space. This is a temporal-validity difference, not evidence that either source is corrupt.

**Decision:** keep the live API (`ip_lookup.csv`) as the modelling source because it also supplies `proxy` and `hosting`, which the static file does not. The static file is documented as an offline / fallback cross-check, not a replacement. A future rebuild that cannot call the API can use the static file, accepting the ~10.8% country disagreement and losing the proxy/hosting flags.

---

## 3. Country risk data — CPI (Wikipedia)

| Field | Value |
|---|---|
| **Source** | Wikipedia: Corruption Perceptions Index |
| **URL** | https://en.wikipedia.org/wiki/Corruption_Perceptions_Index |
| **Raw HTML** | `data/interim/cpi_raw.html` |
| **Output** | `data/interim/cpi.csv` (Contract C3) |
| **CPI year used** | 2026 (most recent scores on Wikipedia at time of scrape; dataset purchases are from 2015 — noted as a limitation) |
| **Scraped on** | 2026-11-17 |
| **Countries with score** | 182 |
| **Countries matched to IP data** | 126 / 133 (94.7%) |
| **Countries unmatched** | 7 — Guadeloupe, Isle of Man, Jersey, Monaco, Palau, Puerto Rico, Reunion (non-sovereign territories not scored by Transparency International) |
