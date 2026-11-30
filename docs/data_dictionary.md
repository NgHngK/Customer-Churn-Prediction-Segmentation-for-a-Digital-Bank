# Data Dictionary — Standalone Synthetic Digital Bank Dataset

**Snapshot Date:** `2025-12-31`  
**Observation Window:** `2025-01-01` to `2025-12-31` (12 months)  
**Reproducibility Seed:** `SEED = 42` (`src/data_engineering/generate_synthetic_data.py`)  
**Primary Join Key:** `customer_id` (`CUST-100001` – `CUST-110000`)  
**Data Independence:** 100% self-contained synthetic dataset generated from scratch using a forward causal model in Python (`Faker` + `NumPy` + `Pandas`), with zero dependency on external CSV files.

---

## 1. Data Architecture Overview

| Table / File | Layer | Grain | Raw Rows | Columns | Size | Purpose |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `data/raw/customers_raw.csv` | Synthetic Raw | 1 row per customer (+0.5% raw dup) | 10,050 | 17 | 1.31 MB | Demographics, account profile, channel preference, last tx date, churn label |
| `data/raw/monthly_behavior_raw.csv` | Synthetic Raw | 1 row per customer-month (+0.4% raw dup) | 120,480 | 9 | 5.11 MB | 12-month transactions, spending, app logins, channel split, failed tx |
| `data/raw/customer_complaints_raw.csv` | Synthetic Raw | 1 row per support ticket (+0.8% raw dup) | 6,435 | 8 | 0.44 MB | Customer service complaints, resolution speed, CSAT score |

---

## 2. Table 1 — `data/raw/customers_raw.csv` (17 Columns)

| Column Name | Data Type | Unit | Valid Range / Values | Generation Logic & Business Assumption |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | `string` | ID | `CUST-100001` – `CUST-110000` | Unique sequential customer identifier. *Raw defect: 50 duplicate rows.* |
| `full_name` | `string` | Text | Non-empty European full name | Generated via localized `Faker` (`fr_FR`, `de_DE`, `es_ES`) matching `country` and `gender` (`first_name_male` / `first_name_female` + `last_name`). |
| `email` | `string` | Email | Valid email (`name@domain`) | Built from ASCII-normalized `full_name` + last 3 digits of `customer_id` + country-specific email domain. *Raw defect: 150 missing.* |
| `country` | `string` | Category | `France`, `Germany`, `Spain` | Categorical draw with weights `50%` France, `25%` Germany, `25%` Spain. *Raw defect: 100 inconsistent casing/codes (`france`, `DE`, `ES `).* |
| `gender` | `string` | Category | `Male`, `Female` | Categorical draw (`52%` Male, `48%` Female). |
| `age` | `int64` | Years | `18` – `85` (clean) | Truncated `Normal(mean=39, sd=11.5)` clipped to `[18, 85]`. *Raw defect: 40 invalid ages (`-5`, `0`, `8`–`15`, or `115`–`154`).* |
| `tenure` | `int64` | Years | `0` – `10` | Uniform integer `[0, 10]` logically capped by `age - 18` so young adults cannot have impossible tenure. |
| `account_open_date` | `date` (`YYYY-MM-DD`) | Date | `2014-12-31` – `2025-12-01` | Derived as `SNAPSHOT_DATE - (tenure * 365 + Uniform(0, 364))` days (`Uniform(30, 359)` when `tenure == 0`). |
| `credit_score` | `float64` (clean: `int64`) | Points | `350` – `850` | `Normal(615 + 0.75*(age-39) + 3.5*tenure + 0.00025*(salary-80k), sd=88)` clipped to `[350, 850]`. *Raw defect: 100 missing.* |
| `estimated_salary` | `float64` | EUR / year | `18,000.00` – `220,000.00` | `LogNormal(log(72k), 0.45)` adjusted by mid-career age curve (peak around age 46) and country multiplier (`Germany 1.12`, `France 1.00`, `Spain 0.88`). |
| `balance` | `float64` | EUR | `0.00` – `260,000.00` (clean) | ~30% zero-balance transactional accounts (~8% in Germany, ~38% in France/Spain); positive balances drawn from `Normal(70k + 0.35*salary + 1.2k*tenure, 35k)` clipped `[2.5k, 260k]`. *Raw defect: 50 negative balances.* |
| `products_number` | `int64` | Count | `1`, `2`, `3`, `4` | Categorical draw (`48%` 1, `42%` 2, `8%` 3, `2%` 4). |
| `credit_card` | `int64` | Binary | `0` (No), `1` (Yes) | Logistic draw increasing with `credit_score` and `estimated_salary`. |
| `active_member` | `int64` | Binary | `0` (Inactive), `1` (Active) | Logistic draw (~54% active), slightly higher for 2-product customers and slightly lower for >55 age group. |
| `preferred_channel` | `string` | Category | `Mobile App`, `ATM`, `Branch` | Sampled from age- and activity-dependent channel affinities (`<35`: ~76% Mobile App; `35–55`: ~56%; `>55`: ~28% Mobile App, ~36% ATM, ~36% Branch; `+8%` Mobile App for active members). *Raw defect: 200 inconsistent formats.* |
| `last_tx_date` | `date` (`YYYY-MM-DD`) | Date | `2024-10-01` – `2025-12-31` | Derived directly from the customer's latest month with `tx_count > 0` in `monthly_behavior`, ensuring exact cross-table consistency for RFM **Recency**. |
| `churn` | `int64` | Binary | `0` (Retained), `1` (Churned) | **Target variable (~15.89% churn rate).** Forward causal logistic model combining `age`, `active_member`, `country`, `products_number`, `balance`, `credit_score`, Q4-vs-Q3 transaction drop, total & unresolved complaints, failed transactions, and Gaussian noise (`sd = 0.55`). |

---

## 3. Table 2 — `data/raw/monthly_behavior_raw.csv` (9 Columns)

| Column Name | Data Type | Unit | Valid Range / Values | Generation Logic & Business Assumption |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | `string` | ID | Must exist in `customers_raw` | Foreign key repeated across 12 months per customer. |
| `year_month` | `string` (`YYYY-MM`) | Month | `2025-01` – `2025-12` | Calendar month of aggregated behavioral metrics. |
| `tx_count` | `int64` | Transactions / month | `0` – `120` | `Poisson(base_rate * seasonality * trend_multiplier)`. Base rate increases with `active_member`, positive `balance`, `products_number >= 2`, `credit_card`, and `LogNormal(0, 0.36)` customer heterogeneity. Seasonality reflects European retail banking (Jan/Feb `0.88–0.90`, Summer `1.05–1.08`, Nov/Dec `1.10–1.18`). Trajectory archetypes (growing, stable, mild decline, sharp H2 decline) are probabilistically driven by latent dissatisfaction. |
| `tx_total_amount` | `float64` | EUR / month | `>= 0.00` (clean) | `tx_count * monthly_avg_ticket`, where `base_ticket = 45 + 0.00075 * estimated_salary + 0.00045 * balance` × `LogNormal(0, 0.28)`. *Raw defects: 960 missing, 360 negative sign errors.* |
| `app_login_count` | `float64` (clean: `int64`) | Logins / month | `0` – `150` (clean) | `Poisson(base_login * seasonality * trend_multiplier)`, driven by `active_member` (`24` vs `9`) and customer mobile channel affinity. *Raw defects: 1,440 missing (SDK drop), 240 outliers (`250–600`).* |
| `mobile_tx_count` | `int64` | Transactions / month | `0` – `tx_count` | Multinomial split of `tx_count` via customer channel probabilities (`mobile + atm + branch == tx_count`). |
| `atm_tx_count` | `int64` | Transactions / month | `0` – `tx_count` | Multinomial split of `tx_count` for ATM transactions. |
| `branch_tx_count` | `int64` | Transactions / month | `0` – `tx_count` | Multinomial split of `tx_count` for physical branch transactions. |
| `failed_tx_count` | `int64` | Transactions / month | `0` – `tx_count` | `Binomial(tx_count, p_fail)` where `p_fail` increases with latent dissatisfaction and `products_number >= 3`. |

---

## 4. Table 3 — `data/raw/customer_complaints_raw.csv` (8 Columns)

| Column Name | Data Type | Unit | Valid Range / Values | Generation Logic & Business Assumption |
| :--- | :--- | :--- | :--- | :--- |
| `ticket_id` | `string` | ID | `TKT-2025-000001` – `TKT-2025-XXXXXX` | Unique support ticket ID (before raw duplicate injection). |
| `customer_id` | `string` | ID | Must exist in `customers_raw` | Foreign key. Annual ticket count per customer drawn from `Poisson(0.22 + 0.42*max(dissat, 0) + 0.30*(products>=3) + min(0.05*failed_tx, 0.35))`. |
| `complaint_date` | `date` (`YYYY-MM-DD`) | Date | `2025-01-01` – `2025-12-31` | Uniform across 2025; H2-weighted (`Beta(1.5, 1.0)`) for dissatisfied customers. |
| `complaint_category` | `string` | Category | `App Bug`, `Fee Dispute`, `Card Issue`, `Transfer Delay`, `Account Access`, `Product Terms` | Categorical draw (`22%`, `24%`, `18%`, `16%`, `12%`, `8%`). *Raw defect: 127 inconsistent casing/underscores.* |
| `support_channel` | `string` | Category | `In-App Chat`, `Phone`, `Email`, `Branch` | Digital-first categorical draw (`45%`, `28%`, `19%`, `8%`). |
| `resolution_days` | `float64` (clean: `int64`) | Days | `1` – `35` (clean) | Gamma-distributed handling time; longer for dissatisfied customers and unresolved tickets. *Raw defects: 95 missing, 31 invalid (`<0` or `120–240`).* |
| `is_resolved` | `int64` | Binary | `0` (Unresolved), `1` (Resolved) | Logistic draw decreasing with latent dissatisfaction. |
| `satisfaction_score` | `float64` (clean: `int64`) | Rating (1–5) | `1` – `5` | Post-ticket CSAT negatively correlated with unresolved status, `resolution_days`, and dissatisfaction + `Normal(0, 0.75)`. *Raw defect: 191 missing (survey non-response).* |

---

## 5. Documented Raw Ingestion Defects (Input for Module 3 — Data Cleaning)

| Raw Table | Defect Type | Count | Simulated Root Cause | Recommended Cleaning Rule (Module 3) |
| :--- | :--- | :---: | :--- | :--- |
| `customers_raw` | Invalid `age` (`<18` or `>110`) | 40 | Birth-date parsing / form error | Replace out-of-range `[18, 95]` with median age (by `tenure` group) |
| `customers_raw` | Negative `balance` | 50 | Overdraft / ETL sign glitch | Convert via `abs(balance)` or clip to `0` (document business rule) |
| `customers_raw` | Missing `email` | 150 | Optional onboarding field | Impute `"unknown@missing.local"` + add `email_missing` flag |
| `customers_raw` | Missing `credit_score` | 100 | Credit bureau API timeout | Impute median `credit_score` (by `country` / `credit_card`) |
| `customers_raw` | Inconsistent `preferred_channel` | 200 | Unstandardized CRM entry | Strip, lowercase & map to `{Mobile App, ATM, Branch}` |
| `customers_raw` | Inconsistent `country` | 100 | ISO-2 vs full name mix | Strip & map `{fr, de, es}` / uppercase to `{France, Germany, Spain}` |
| `customers_raw` | Duplicate rows | 50 | Re-run ETL batch | Drop exact duplicates on `customer_id` |
| `monthly_behavior_raw` | Missing `app_login_count` | 1,440 | Mobile SDK telemetry drop | Impute customer median (fallback: active-group median) |
| `monthly_behavior_raw` | Missing `tx_total_amount` | 960 | Nightly settlement timeout | `0.0` if `tx_count == 0`, else `tx_count * customer_avg_ticket` |
| `monthly_behavior_raw` | Negative `tx_total_amount` | 360 | Unreconciled refund sign bug | Take `abs(tx_total_amount)` |
| `monthly_behavior_raw` | Outlier `app_login_count` (`250–600`) | 240 | Auth retry loop / bot spike | Cap at P99 / upper fence |
| `monthly_behavior_raw` | Duplicate rows | 480 | Duplicate batch ingestion | Drop duplicates on `(customer_id, year_month)` |
| `customer_complaints_raw` | Missing `satisfaction_score` | 191 | Skipped CSAT survey | Impute median by `is_resolved` + `csat_missing` flag |
| `customer_complaints_raw` | Missing `resolution_days` | 95 | Open / unclosed ticket | Impute median by `is_resolved` |
| `customer_complaints_raw` | Inconsistent `complaint_category` | 127 | Multi-portal free-text | Normalize casing & `_` → canonical 6 categories |
| `customer_complaints_raw` | Invalid `resolution_days` (`<0` or `>120`) | 31 | System clock / timestamp bug | Fix negative via `abs()` & cap to `[1, 35]` |
| `customer_complaints_raw` | Duplicate tickets | 51 | Double-submitted web form | Drop exact duplicates on `ticket_id` |
