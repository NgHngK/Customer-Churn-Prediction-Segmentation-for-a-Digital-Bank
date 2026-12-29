# Data generation and preparation

The main dataset contains 10,000 customers from France, Germany and Spain, including 2,037 churners (20.37%). The original 12 columns and churn labels come from [Bank Customer Churn Dataset](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset). The source has no transaction history or churn dates, so we generate activity for 2025 using a fixed seed of 42. The observation date is 31 December 2025, and the final report assumes a 12-month prediction period from January to December 2026. Quarterly risk can be estimated as `1 - (1 - p) ** 0.25` under constant risk, but actual churn dates are not available.

## Data generation

A hidden dissatisfaction score combines random noise, inactive status and the original churn label: `D = N(0, 1) + 0.2 * inactive + 1.3 * churn`. It affects the chance of declining activity, dormancy, failed transactions and complaints. The score is not exported. The behavioral records are therefore simulated signals, not observed predictors of future churn.

The generator creates account opening dates consistent with tenure and assigns a preferred channel using age and activity. Each customer follows one of five activity patterns (stable, gradual decline, sharp decline, temporary dip or growth). Monthly transactions and logins depend on this pattern, the original profile and seasonal effects. Spending uses successful transactions, and monthly balances are calculated backward from the original December balance so that cash flows remain consistent. Complaints depend on failed transactions and dissatisfaction. Unresolved tickets have a waiting time but no resolution time or satisfaction score.

| Activity path | Stayed | Churned |
| --- | ---: | ---: |
| Stable | 49.4% | 32.5% |
| Gradual decline | 12.4% | 24.5% |
| Sharp decline | 12.3% | 25.8% |
| Temporary dip | 12.2% | 8.0% |
| Growth | 13.7% | 9.2% |

The generator also adds duplicate records, missing values, outliers and inconsistent names to test the cleaning process. Only generated fields are changed during cleaning.

## Dataset structure

| File | Description | Records / columns |
| --- | --- | --- |
| `data/kaggle/bank_customer_churn.csv` | Original customer profiles and churn | 10,000 × 12 |
| `data/synthetic_raw/customer_profile_raw.csv` | Generated profile extension | 10,050 rows |
| `data/synthetic_raw/monthly_behavior_raw.csv` | Monthly behavior before cleaning | 118,303 rows |
| `data/synthetic_raw/customer_complaints_raw.csv` | Complaints before cleaning | 7,505 rows |
| `data/cleaned/customer_profile_clean.csv` | Original profiles plus generated attributes | 10,000 × 15 |
| `data/cleaned/monthly_behavior_clean.csv` | Clean monthly records | 117,832 rows |
| `data/cleaned/customer_complaints_clean.csv` | Clean complaint records | 7,446 rows |
| `data/final/final_merged.csv` | Customer-level merged data | 10,000 × 46 |
| `data/final/final_features.csv` | Final model and RFM feature table | 10,000 × 61 |

The merged dataset adds generated records to the same Kaggle customers. It does not combine two separate groups of customers. The final feature table contains one row per customer, and the `split` column stores a stratified 80/20 train-test split with seed 42.

## Cleaning and validation

| Issue | Count before cleaning | Treatment |
| --- | ---: | --- |
| Duplicate profiles / months / tickets | 50 / 471 / 59 | Keep the first record for each key |
| Inconsistent channel / complaint names | 201 / 149 | Standardize categories |
| Missing / impossible logins | 1,425 / 234 | Use zero when no transaction occurs, otherwise the customer median |
| Missing / negative settled amounts | 947 / 341 | Estimate from successful transactions, cap at outflow, correct signs |
| Missing ratings / missing / negative resolution times | 209 / 103 / 34 | Correct signs, impute from resolved cases, respect the snapshot cutoff |

All 16 integrity checks passed in the reported run. They cover source fields, unique keys, balances, cash flows, transaction counts, account dates, dormancy and ticket dates. Trend measures use full months only and need at least three months. Values with no business meaning remain missing rather than being replaced with zero.

The strongest single behavioral feature has ROC-AUC 0.656, and no missing-value pattern exceeds 0.586. These checks show that no single measure directly reveals the label, but they do not remove the dependence between the simulated behavior and churn.

## Data dictionary

The original profile contains `customer_id`, `credit_score`, `country`, `gender`, `age`, `tenure`, `balance`, `products_number`, `credit_card`, `active_member`, `estimated_salary` and `churn`. Balances and salaries use euros; tenure is in years. The target is binary.

| Profile extension | Meaning |
| --- | --- |
| `account_open_date` | Account opening date |
| `preferred_channel` | Mobile App, ATM or Branch |
| `last_tx_date` | Date of the last successful transaction |

| Monthly field | Meaning |
| --- | --- |
| `customer_id`, `year_month` | Customer and month key |
| `tx_count`, `failed_tx_count` | Attempted and failed transactions |
| `tx_total_amount` | Settled spending in EUR; failed transactions move no money |
| `app_login_count` | App logins |
| `mobile_tx_count`, `atm_tx_count`, `branch_tx_count` | Transactions by channel; sum to `tx_count` |
| `monthly_inflow`, `monthly_outflow`, `ending_balance` | Monthly cash flows and closing balance in EUR |

| Complaint field | Meaning |
| --- | --- |
| `ticket_id`, `customer_id` | Ticket and customer keys |
| `complaint_date` | Ticket date |
| `complaint_category`, `support_channel` | Complaint type and support channel |
| `is_resolved` | Resolution status (0/1) |
| `resolution_days` | Days to resolve a closed ticket (0–120) |
| `pending_days` | Days waiting at the snapshot for an open ticket |
| `satisfaction_score` | Rating from 1 to 5 for a resolved ticket |
| `csat_missing_flag` | Rating was missing before cleaning |

The following 31 aggregated measures are added to the 15 profile fields in `final_merged.csv`.

| Aggregated field | Meaning |
| --- | --- |
| `recency_days` | Days since the last successful transaction |
| `active_months_2025`, `full_active_months_2025` | Months with records and full months, respectively |
| `has_sufficient_trend_history` | At least three full months |
| `tx_count_12m`, `successful_tx_12m`, `failed_tx_12m` | Annual attempted, successful and failed transactions |
| `mobile_tx_12m`, `atm_tx_12m`, `branch_tx_12m` | Annual transactions by channel |
| `tx_amount_12m`, `net_cashflow_12m` | Annual settled spending and inflows minus outflows (EUR) |
| `avg_monthly_tx_2025`, `avg_monthly_logins_2025` | Average transactions and logins per active month |
| `avg_monthly_amount_2025`, `avg_monthly_complaints` | Annual spending or complaints divided by active months |
| `tx_trend_slope_12m`, `login_trend_slope_12m`, `balance_trend_slope_12m` | Monthly linear slope divided by the mean |
| `tx_cv_12m` | Standard deviation divided by mean monthly transactions |
| `tx_h2_vs_h1_ratio`, `tx_q4_vs_q3_ratio` | Later-period activity divided by earlier-period activity |
| `complaints_12m`, `unresolved_complaints_12m` | All and open tickets |
| `avg_resolution_days`, `avg_pending_days`, `avg_csat_score` | Average resolution time, pending time and satisfaction |
| `has_complaint_12m`, `has_csat_rating` | Complaint and rating flags (0/1) |
| `mobile_tx_share`, `failed_tx_rate` | Mobile or failed transactions divided by attempted transactions |

Feature engineering adds 15 columns in `final_features.csv`.

| Field | Meaning |
| --- | --- |
| `age_group`, `product_group` | Age bands and product groups (1, 2, 3+) |
| `has_balance` | Positive balance flag |
| `balance_to_income` | Balance divided by salary, using a minimum salary of €12,000 |
| `inactive_50_plus` | Inactive customer aged 50 or above |
| `avg_payment` | Settled spending divided by successful transactions |
| `is_dormant` | More than 60 days since last transaction |
| `tx_last3_vs_before`, `login_last3_vs_before` | (Oct–Dec average + 1) / (Jan–Sep average + 1) |
| `has_open_complaint` | At least one unresolved complaint |
| `R_score`, `F_score`, `M_score` | Quintile scores from 1 to 5 for recency, frequency and monetary value |
| `rfm_segment` | RFM customer group |
| `split` | Train or test membership |

## Earlier standalone dataset

`data/raw_synthetic/customer_master_clean.csv` contains an earlier, fully simulated set of 10,000 customers with a quarterly churn target for Q1 2026 (18.13% churn in the original data documentation). Its profiles, labels and behavior are simulated independently of the Kaggle dataset. It is only used for the additional Customer Intelligence analysis. The earlier generator and cleaning scripts are not part of the current branch; the stored file is the input for this check. Do not confuse it with the `Synthetic` feature set in classification, which uses the same Kaggle customers as the main dataset.

## How to run

From the repository root, after installing the dependencies:

```bash
python data_engineering/generate_synthetic.py
python data_engineering/clean_and_merge.py
python data_engineering/build_features.py
python data_engineering/validate_data.py
```

`cleaning_utils.py` provides cleaning and aggregation functions. The first three commands write the raw, clean and final files; the last checks their consistency. See Sections 2 and 3 and Appendices A and B of the [final report](../docs/Business%20Analytics-1.pdf) for the full design.
