# Kaggle-based behavioral data

The 10,000 customers, their 12 columns and their churn labels come from the Kaggle dataset and are not changed. Python adds their 2025 behavior. Snapshot date: 2025-12-31. `churn = 1` is **assumed** to mean the customer leaves in Q1 2026; Kaggle gives no date.

## Run

```bash
python data_engineering/generate_synthetic.py
python data_engineering/clean_and_merge.py
python data_engineering/validate_data.py
python data_engineering/build_features.py
```

| Folder | Content |
|---|---|
| `data/kaggle/` | Kaggle file |
| `data/synthetic_raw/` | Generated tables with injected defects (3 files) |
| `data/cleaned/` | Clean tables: `customer_profile_clean.csv`, `monthly_behavior_clean.csv`, `customer_complaints_clean.csv` |
| `data/final/` | `final_merged.csv`: the complete dataset, 10,000 rows, 46 columns. `final_features.csv`: the same plus engineered features, 61 columns |

## How behavior is generated

| Topic | Assumption |
|---|---|
| Churn | Adds 1.3 to a hidden dissatisfaction score that also has random noise (standard deviation 1). Only this score affects behavior |
| Dissatisfaction | Raises the chance of declining activity, failed transactions, dormancy, complaints and slow resolution. Not exported |
| Activity | Depends on `active_member`, `products_number`, `credit_card`, zero balance, country seasonality and one of five yearly patterns |
| Dormant customers | Only inactive members with at least one year of tenure. The chance is 9% at neutral dissatisfaction and rises with it. Transactions stop between May and November until the snapshot: no spending, no income, flat balance, 8% of usual logins, few complaints |
| Complaint resolution | Most tickets take 1-35 days. The others take 36-120 days, and 15% of those are never resolved |
| Channels | Younger customers use mobile more, older customers use ATM and branch more |
| Income | 72% of `estimated_salary` / 12, plus bonus months. The 598 customers with a salary below 12,000 are assumed to have other income (total 12,000 to 18,000 per year) |
| Spending | Payment size grows with income; average spending is capped at 70% of net income |
| Balance | Computed backwards so December equals the Kaggle `balance`. Customers with declining activity also withdraw 2-8% per month at most |
| Zero balance (36%) | Pass-through account: money in equals money out each month |
| Accounts opened in 2025 | Data starts in the opening month. The first inflow includes the opening deposit |

## Data dictionary

`customer_profile_clean.csv`: the 12 Kaggle columns plus

| Column | Type | Unit | Range | Logic |
|---|---|---|---|---|
| `account_open_date` | date | day | 2015-01-04 to 2025-12-15 | Consistent with `tenure` in completed years |
| `preferred_channel` | string | - | Mobile App, ATM, Branch | Drawn by age and activity; raises use of that channel |
| `last_tx_date` | date | day | up to 2025-12-31 | Last month with a successful transaction |

`monthly_behavior_clean.csv`: one row per customer and month

| Column | Type | Unit | Range | Logic |
|---|---|---|---|---|
| `customer_id` | int | - | Kaggle IDs | Key |
| `year_month` | string | month | 2025-01 to 2025-12 | Starts at the opening month |
| `tx_count` | int | transactions | 0-120 | Poisson |
| `tx_total_amount` | float | EUR | >= 0 | Successful transactions x payment size |
| `app_login_count` | int | logins | 0-150 | Poisson, by activity and mobile use |
| `mobile_tx_count`, `atm_tx_count`, `branch_tx_count` | int | transactions | 0 to `tx_count` | Sum to `tx_count` |
| `failed_tx_count` | int | transactions | 0 to `tx_count` | 1% failure rate, 2% if very dissatisfied |
| `monthly_inflow`, `monthly_outflow` | float | EUR | >= 0 | Outflow includes `tx_total_amount`, bills and transfers |
| `ending_balance` | float | EUR | >= 0 | Previous balance + inflow - outflow |

`customer_complaints_clean.csv`: one row per ticket

| Column | Type | Unit | Range | Logic |
|---|---|---|---|---|
| `ticket_id`, `customer_id` | string, int | - | - | Keys |
| `complaint_date` | date | day | 2025 | Driven by dissatisfaction and failed transactions |
| `complaint_category`, `support_channel` | string | - | 6 and 4 values | Fixed probabilities |
| `is_resolved` | int | 0/1 | 0-1 | Less likely when dissatisfied |
| `resolution_days` | float | days | 0-120 | Resolved tickets only |
| `pending_days` | float | days | 0-364 | Open tickets only |
| `satisfaction_score` | float | points | 1-5 | Resolved tickets only; lower when slow |
| `csat_missing_flag` | int | 0/1 | 0-1 | Score was missing before cleaning |

`final_merged.csv`: `customer_profile_clean` plus 31 columns summarizing the two tables above

| Column | Type | Unit | Logic |
|---|---|---|---|
| `recency_days` | int | days | Snapshot minus `last_tx_date`. Above 60 = dormant |
| `active_months_2025`, `full_active_months_2025` | int | months | Months with data; the second excludes a partial opening month |
| `has_sufficient_trend_history` | int | 0/1 | At least 3 full months |
| `tx_count_12m`, `successful_tx_12m`, `failed_tx_12m` | int | transactions | Yearly totals |
| `mobile_tx_12m`, `atm_tx_12m`, `branch_tx_12m` | int | transactions | Yearly totals by channel |
| `tx_amount_12m`, `net_cashflow_12m` | float | EUR | Yearly spending; yearly inflow minus outflow |
| `avg_monthly_tx_2025`, `avg_monthly_logins_2025` | float | per month | Average over months with data |
| `avg_monthly_amount_2025`, `avg_monthly_complaints` | float | EUR, tickets per month | Yearly total / `active_months_2025` |
| `tx_trend_slope_12m`, `login_trend_slope_12m`, `balance_trend_slope_12m` | float | share per month | Linear slope / mean; empty with too little history |
| `tx_cv_12m` | float | ratio | Standard deviation / mean of monthly transactions |
| `tx_h2_vs_h1_ratio`, `tx_q4_vs_q3_ratio` | float | ratio | Later period / earlier period |
| `complaints_12m`, `unresolved_complaints_12m` | int | tickets | Yearly totals |
| `avg_resolution_days`, `avg_pending_days`, `avg_csat_score` | float | days, days, points | Empty when there is no matching ticket |
| `has_complaint_12m`, `has_csat_rating` | int | 0/1 | Flags |
| `mobile_tx_share`, `failed_tx_rate` | float | ratio | Share of `tx_count_12m` |

`final_features.csv`: `final_merged` plus 15 columns from `data_engineering/build_features.py`

| Column | Type | Unit | Range | Logic |
|---|---|---|---|---|
| `age_group` | string | - | 18-29, 30-39, 40-49, 50-59, 60+ | Bands of `age` |
| `product_group` | string | - | 1, 2, 3+ | Bands of `products_number` |
| `has_balance` | int | 0/1 | 0-1 | `balance` > 0 |
| `balance_to_income` | float | ratio | 0-17.1 | `balance` / `estimated_salary`, with salary raised to at least 12,000 |
| `inactive_50_plus` | int | 0/1 | 0-1 | Age 50 or more and not an active member |
| `avg_payment` | float | EUR | >= 0 | `tx_amount_12m` / `successful_tx_12m` |
| `is_dormant` | int | 0/1 | 0-1 | `recency_days` > 60 |
| `tx_last3_vs_before`, `login_last3_vs_before` | float | ratio | > 0 | (October-December average + 1) / (average of earlier months + 1); empty if the account opened in the last 3 months |
| `has_open_complaint` | int | 0/1 | 0-1 | `unresolved_complaints_12m` > 0 |
| `R_score`, `F_score`, `M_score` | int | points | 1-5 | Quintiles of recency (5 = most recent), transactions per month and spending per month |
| `rfm_segment` | string | - | 5 names | Champions, High value cooling, Hibernating, Recent low value, Average; from the three scores |
| `split` | string | - | train, test | 80/20 stratified by churn, seed 42 |

The Kaggle columns are not generated: `credit_score` (350-850), `country`, `gender`, `age` (18-92), `tenure` (0-10 years), `balance` (EUR), `products_number` (1-4), `credit_card` (0/1), `active_member` (0/1), `estimated_salary` (EUR per year), `churn` (0/1).

## Cleaning

Defects are injected only into synthetic fields, so cleaning never changes Kaggle values.

| Issue | Before | After | Treatment |
|---|---|---|---|
| Duplicate rows (customers / months / tickets) | 50 / 471 / 59 | 0 | Keep first |
| Inconsistent channel names | 201 | 0 | Map to 3 names |
| Inconsistent complaint categories | 149 | 0 | Map to 6 names |
| Missing or impossible logins (above 150) | 1,659 | 0 | 0 in months without transactions, otherwise customer median |
| Missing amounts | 947 | 0 | Customer's median payment x successful transactions, limited to outflow |
| Negative amounts | 341 | 0 | Absolute value |
| Missing score / resolution days (resolved tickets) | 209 / 103 | 0 | Median |

## Validation

All 16 integrity rules pass. Cross-validated AUC with default models:

| Features | Logistic Regression | Gradient boosting |
|---|---|---|
| Kaggle profile only | 0.766 | 0.865 |
| Behavior only | 0.761 | 0.769 |
| Both | 0.820 | 0.888 |

The strongest single behavior feature has an AUC of 0.66, so none reveals the label by itself.
