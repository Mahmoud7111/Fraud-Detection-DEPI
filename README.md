# Checkout Fraud Screening

A DEPI data science capstone project that explores how e-commerce orders can be ranked for fraud review. The project combines transaction data, IP geolocation and country-level CPI enrichment, point-in-time feature engineering, model evaluation, a historical dashboard, and a Streamlit scoring prototype.

**Explore the app:** [Fraud Screening on Streamlit](https://fraud-detection-depi.streamlit.app)

> This is a research and coursework prototype, not a production fraud-prevention service. It scores orders submitted by a user; it does not monitor a live checkout stream or make a final merchant decision.

## Project at a glance

| Item | Summary |
|---|---|
| Problem | Prioritize potentially fraudulent orders for human review |
| Dataset | 151,112 historical e-commerce transactions, dated 2015-01-01 to 2015-12-16 |
| Target | **class**: 1 = fraud, 0 = legitimate |
| Overall fraud rate | 9.36% |
| Model | Histogram Gradient Boosting, using 19 engineered features |
| Test PR-AUC | **0.1461** on a later chronological holdout |
| App | Streamlit pages for order scoring, historical analysis, and model results |

## Why this project

A merchant cannot manually inspect every order. The model assigns each submitted order a ranking score so a reviewer can look at the highest-risk orders first. At the chosen threshold, orders at or above the cutoff are flagged for review; a human reviewer makes the final decision.

Fraud is the minority class, so accuracy alone is misleading. A model can appear accurate by approving almost every order. We therefore compare models primarily with **PR-AUC** and also report precision, recall, ROC-AUC, and results at practical review capacities.

## Results

The final model was selected using validation data. The chronological test set was held back until the model and threshold were fixed.

**Test set:** 22,668 orders, including 1,034 frauds (4.56%).

| Test metric | Result |
|---|---:|
| PR-AUC (average precision) | **0.1461** |
| ROC-AUC | 0.6611 |
| Precision at the saved threshold | 22.76% |
| Recall at the saved threshold | 34.33% |
| F1 at the saved threshold | 0.2737 |
| Orders flagged for review | 1,560 (6.88%) |
| Fraud orders flagged | 355 of 1,034 |

The threshold is **0.511358**. It was selected on validation data using maximum F1; it is not a universal business cutoff.

The ranking is also useful when review capacity is fixed:

| Review queue | Orders reviewed | Fraud orders in queue | Precision | Lift over random |
|---|---:|---:|---:|---:|
| Highest-risk 1% | 227 | 75 | 33.0% | 7.2× |
| Highest-risk 5% | 1,134 | 269 | 23.7% | 5.2× |
| Highest-risk 100 | 100 | 34 | 34.0% | 7.5× |

These are retrospective results on this dataset. “Flagged” means selected for review; it does not mean fraud was prevented or money was recovered. The score is used for ranking and is not presented as a calibrated probability.

## Data and approach

The primary source is the [Fraud E-Commerce dataset on Kaggle](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce). The project also uses IP geolocation from [ip-api.com](http://ip-api.com/) and a country-name mapping to CPI scores from the [Corruption Perceptions Index](https://en.wikipedia.org/wiki/Corruption_Perceptions_Index).

The pipeline follows these steps:

1. **Collect enrichment data.** Convert and deduplicate IP addresses, query the geolocation service, and prepare a country-to-CPI crosswalk.
2. **Clean and merge.** Parse timestamps, standardize categories, and join the IP and CPI data while checking that joins do not drop transactions.
3. **Build features.** Create 19 numeric features, including time, order value, demographics, browser and channel indicators, IP/CPI signals, and historical device/IP sharing counts.
4. **Split chronologically.** Use the oldest 70% for training, the next 15% for validation, and the latest 15% for testing. This better represents scoring future orders than a random split.
5. **Compare and evaluate models.** Select a model using validation PR-AUC, set its review threshold using validation data, then evaluate once on the held-out test period.

Shared-device and shared-IP counts use a chronological expanding window: an order can only use transaction history available by its purchase time. Raw identifiers such as **user_id**, **device_id**, **ip_address**, and **transaction_id** are not passed to the model.

## The Streamlit app

The [deployed app](https://fraud-detection-depi.streamlit.app) has four pages:

- **Home:** project summary and a clearly labeled illustrative triage example.
- **Order Screening:** score a single order or upload a CSV, inspect the results, and download scored output.
- **Historical Overview:** explore fraud patterns in the historical data.
- **Model Results:** review the selected model’s evaluation results.

For a CSV upload, the required columns are **user_id**, **signup_time**, **purchase_time**, **purchase_value**, **device_id**, **source**, **browser**, **sex**, **age**, and **ip_address**. An optional **order_ref** is retained in the output; see [the sample batch](app/sample_batch.csv) for a working example. Results include a risk score, rank, review flag, and any row-level error.

The dashboard can use a committed snapshot when the raw dataset is unavailable. The scoring app uses the saved model and packaged lookup files. Uploaded order data is processed in memory and is not stored by the app.

## Run the app locally

The repository includes the saved model, lookup bundle, and dashboard snapshot needed to run the app without the raw dataset.

~~~bash
# From the repository root
conda env create -f environment-dev.yml
conda activate fraud-detection
streamlit run app/main.py
~~~

For an app-only environment, install the runtime dependencies from **requirements.txt** instead:

~~~bash
python -m pip install -r requirements.txt
~~~

The Conda file is for local development; **requirements.txt** is the smaller Streamlit runtime manifest.

Run the automated checks with:

~~~bash
pytest tests/ -v
~~~

## Deployment

The public demo is hosted on Streamlit Community Cloud. To deploy this repository, use **app/main.py** as the app entry point; Cloud installs the pinned runtime packages from **requirements.txt**. The committed model bundle, lookup files, and dashboard snapshot let the demo run without the excluded raw dataset.

## Rebuild the data and model

The raw dataset is not stored in this repository. To reproduce the pipeline, obtain **Fraud_Data.csv** and its companion **IpAddress_to_Country.csv** from the Kaggle source and place them in **data/raw/**. Then run these commands from the repository root:

~~~bash
python scripts/01_collect_ips.py
python scripts/02_scrape_cpi.py
python scripts/03_build_dataset.py
python scripts/04_build_features.py
python scripts/05_train.py
~~~

The IP collection step makes external API requests, is rate-limited, and saves progress so it can resume. The CPI scraper also needs network access. Once the model or source data changes, rebuild the deployment assets:

~~~bash
python scripts/09_package_deploy.py
python scripts/10_export_dashboard_snapshot.py
~~~

Detailed data contracts, decisions, and experiment scripts are documented in the linked project notes below.

## Repository map

~~~text
app/          Streamlit app and order-input validation
dashboard/    Historical analysis, model charts, and snapshot fallback
data/         Raw, interim, and processed datasets (not committed)
docs/         Methodology, contracts, results, and experiment notes
models/       Saved model, threshold, input specification, lookup bundle
notebooks/    Exploratory analysis
scripts/      Reproducible data, training, and reporting commands
src/          Reusable data, feature, modeling, evaluation, and scoring logic
tests/        Automated checks using lightweight fixtures
~~~

## Further documentation

- [Project flow](docs/project_flow.md) — architecture and how data moves through the pipeline.
- [Data sources](docs/data_sources.md) and [cleaning log](docs/cleaning_log.md) — collection, enrichment, and cleaning decisions.
- [Features](docs/features.md), [feature availability](docs/feature_availability.md), and [data audit](docs/data_audit.md) — feature definitions, checkout-time caveats, and dataset quirks.
- [Split strategy](docs/split_strategy.md) and [evaluation plan](docs/evaluation_plan.md) — validation and test methodology.
- [Model card](docs/model_card.md) — model comparison, test metrics, ablations, and limitations.
- [Instructor results report](docs/instructor_results_report.md) and [instructor summary](docs/instructor_summary.md) — stakeholder-oriented interpretation.
- [Experiments log](docs/experiments_log.md) — results from the additional studies.

## Limitations and interpretation

- The transactions are historical (about 2015); performance on present-day merchant data is unknown.
- A large January 2015 one-second purchase burst is concentrated in the training period. It affects the class balance and is documented in the model card and data audit.
- IP and CPI enrichment queried in 2026 is applied to 2015 transactions, so those geographic values are not a time-matched historical snapshot.
- Shared-device and shared-IP counts need prior transaction history. A standalone order without history cannot provide those signals; the app uses first-sighting counts in that case.
- IP and CPI lookups at scoring time use the packaged lookup data. The app does not make a live IP API request.
- The saved threshold reflects this dataset’s fraud prevalence and review trade-off. A real merchant would need to validate the model on its own data and set an appropriate policy.
- The project does not include merchant accounts, persistent user data, or production infrastructure.

## Data handling

Raw transaction and enrichment files are excluded from Git. The app’s small sample batch is for demonstration only. The test suite uses lightweight fixtures rather than the full transaction dataset. Do not upload real customer data to the public demo.
