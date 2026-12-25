> **This report covers the separate standalone dataset** in `data/raw_synthetic/`, used only as a second test of the Customer Intelligence method. The project dataset (Kaggle customers with generated behavior) and its data dictionary are in [kaggle_behavior_data.md](kaggle_behavior_data.md).

# Data Engineering Report — Synthetic Data Generation, Data Dictionary & Data Cleaning

**Project:** Customer Churn Prediction & Segmentation for a Digital Bank  
**Role:** Data Engineer (Modules 1 & 3)  
**Observation Window:** `2025-01-01` – `2025-12-31` (Snapshot Date: `2025-12-31`)  
**Reproducibility:** `SEED = 42` (`src/data_engineering/generate_synthetic_data.py`, `src/data_engineering/clean_data.py`)

---

## 1. Operational Definition of Churn

To align directly with the core business question — *"Which customers are likely to churn in the next quarter, and which segment do they belong to?"* — we define **`churn`** as a **forward-looking next-quarter (Q1 2026) outcome**:

- **`churn = 1` (Churned):** A customer who either **(a) formally closes their primary digital bank account** or **(b) enters full dormancy (0 transactions and 0 app logins for ≥ 90 consecutive days)** during **Q1 2026** (`2026-01-01` – `2026-03-31`).
- **`churn = 0` (Retained):** A customer who maintains an open account and performs at least one transaction or app login during Q1 2026.

All features in `customers_clean.csv`, `monthly_behavior_clean.csv`, `customer_complaints_clean.csv`, and `customer_master_clean.csv` strictly reflect information observable on or before **`2025-12-31`** (including strict snapshot cutoffs on support ticket resolutions and CSAT surveys), guaranteeing **zero temporal data leakage**.

---

## 2. Data Generation Methodology & Team Assumptions

We built a **100% standalone forward causal generative model** in Python (`NumPy`, `Pandas`, `Faker`). Below is the rationale for each design choice and the explicit separation between **external benchmarks** and **team assumptions**:

| Component | Method Chosen | Why This Method? | Benchmark vs. Team Assumption |
| :--- | :--- | :--- | :--- |
| **Customer Salaries (`estimated_salary`)** | **3-tier Log-Normal Mixture** (Low 30%, Mid 50%, High 20%) per country + career-age curve | Captures realistic income inequality (entry-level, middle-class, affluent) aligned with **Eurostat 2024–2025 EU annual gross earnings** (DE ~€48k, FR ~€41k, ES ~€32k). | **Benchmark:** Eurostat country averages.<br>**Assumption:** 30/50/20 tier weights & peak around age 46. |
| **Product Penetration (`products_number`)** | **Ordered Latent Propensity Model** driven by `log(salary)`, `tenure`, `age` + Gaussian noise | Cross-sell adoption grows with income capacity and relationship duration (`tenure`), rather than random assignment. | **Assumption:** Cutpoints yielding realistic 1–4 product spread. |
| **Account Balance (`balance`)** | **Zero-Inflated Log-Normal** (~30% zero-balance transactional accounts; positive balances = `salary × savings_ratio(tenure)`) | Mirrors digital bank reality (pass-through transactional accounts vs. primary savers). | **Assumption:** Savings multiple `0.75 + 0.09*tenure` (`sigma=0.55`). |
| **Monthly Balance Cashflow (`monthly_inflow`, `monthly_outflow`, `ending_balance`)** | **Exact Recursive Cashflow Accounting**: `ending_balance[m] = ending_balance[m-1] + inflow[m] - outflow[m] >= 0`, synced 100% with `customers.balance` (`2025-12`) | Enables financial trajectory analysis (`balance_trend_slope_12m`, `net_cashflow_12m`) and captures balance drawdown / salary shifting before churn, rather than treating balance as a static snapshot. | **Hard Accounting Rule:** Verified `prev_bal + inflow - outflow == ending_balance` (within `€0.02`) and `customers.balance == 2025-12 ending_balance`. |
| **Country Seasonality** | **Distinct 12-month curves** per country (`France`, `Germany`, `Spain`) | Reflects distinct EU spending calendars: **France** (Jan sales, Jul–Aug *Grandes Vacances*, Dec), **Germany** (Apr Easter, Nov–Dec *Weihnachtsgeld*), **Spain** (Jan *Rebajas*, Apr *Semana Santa*, Jul–Aug *Paga Extra*, Dec). | **Benchmark:** EU retail calendar.<br>**Assumption:** Monthly multipliers (`0.88`–`1.16`). |
| **Successful-Only Spend & `last_tx_date`** | Both `tx_total_amount` and `last_tx_date` are computed strictly from **`successful_tx_count = tx_count - failed_tx_count`** | Failed transactions do not settle or move money; excluding them ensures RFM **Recency** & **Monetary** are 100% mutually consistent. | **Hard Accounting Rule:** `tx_total_amount == 0.0` when `successful_tx == 0`, and `0` mismatches between `last_tx_date` month and latest `successful_tx > 0` month. |
| **Causal Monthly Complaints (`resolution_days` vs. `pending_days`)** | Generated **month-by-month (`m = 1..12`)** from dissatisfaction + `failed_tx[m]` & lagged `failed_tx[m-1]`; capped strictly at `2025-12-31` | Guarantees **cause precedes effect**. Resolved tickets (`is_resolved == 1`, resolved `<= 2025-12-31`) record `resolution_days` (`pending_days = NaN`). Unresolved tickets (`is_resolved == 0`) strictly record `resolution_days = NaN`, `satisfaction_score = NaN`, and **`pending_days = (2025-12-31 - complaint_date).days`**. | **Hard Causal & Anti-Leakage Rule:** Verified by automated assertions (`max resolution_date = 2025-12-31`). |
| **Unbiased Full-Year OLS Trends** | **OLS linear slope** (`tx_trend_slope_12m`, `login_trend_slope_12m`) & **CV** (`tx_cv_12m`) computed strictly on **full calendar months** (excluding partial opening months) | Excludes partial first months (`open_year == 2025` & `open_day > 1`) so late-month openings do not create artificial upward slopes. Customers with `< 3` full months receive `NaN` + `has_sufficient_trend_history = 0` so they are never confused with a true `0.0` flat slope. | **Assumption:** Minimum `3` full calendar months required for reliable OLS slope. |
| **Honest N/A CSAT & Complaints** | Retain `NaN` for `avg_csat_score` and `avg_resolution_days` when not applicable, paired with `has_complaint_12m` & `has_csat_rating` flags | Avoids encoding "no complaint" as `0.0` (which falsely appears worse than a 1-star rating). | **Data Modeling Best Practice:** Downstream ML pipelines can impute with flag preservation. |
| **Churn Label (`churn`)** | **Forward Causal Logistic Model** (`sigmoid(linear predictor + noise)`) | Produces realistic stochastic overlap (~`19.74%` churn) and **monotonically decreasing churn with `products_number`** (higher switching cost = stronger retention). | **Assumption:** Logistic weights & noise `sd = 0.55`. |

---

## 3. Data Architecture & Complete Data Dictionary

### 3.1 Table Inventory

| File | Layer | Grain | Rows | Columns | Size |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `data/raw/customers_raw.csv` | Raw | 1 row / customer (+0.5% dup) | 10,050 | 17 | 1.31 MB |
| `data/raw/monthly_behavior_raw.csv` | Raw | 1 row / active customer-month (+0.4% dup) | 113,706 | 12 | 7.31 MB |
| `data/raw/customer_complaints_raw.csv` | Raw | 1 row / ticket (+0.8% dup) | 6,305 | 9 | 0.43 MB |
| `data/processed/customers_clean.csv` | Clean | 1 row / customer | 10,000 | 18 | 1.30 MB |
| `data/processed/monthly_behavior_clean.csv` | Clean | 1 row / active customer-month | 113,253 | 12 | 7.07 MB |
| `data/processed/customer_complaints_clean.csv` | Clean | 1 row / ticket | 6,255 | 10 | 0.44 MB |
| `data/processed/customer_master_clean.csv` | Master | 1 row / customer (analytical base table) | 10,000 | 47 | 2.46 MB |

### 3.2 `customers_raw.csv` / `customers_clean.csv` (18 Columns in Clean)

| Column | Type | Unit | Valid Range / Values | Logic / Business Definition |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | `string` | ID | `CUST-100001` – `CUST-110000` | Primary key across all tables. |
| `full_name` | `string` | Text | Non-empty | Localized `Faker` (`fr_FR`, `de_DE`, `es_ES`) matching `country` & `gender`. |
| `email` | `string` | Email | Valid email / placeholder | ASCII-normalized name + ID suffix + local provider. *Raw defect: 150 null.* |
| `country` | `string` | Category | `France`, `Germany`, `Spain` | 50% FR, 25% DE, 25% ES. *Raw defect: 102 dirty casing/ISO-2 codes.* |
| `gender` | `string` | Category | `Male`, `Female` | 52% Male, 48% Female. |
| `age` | `int64` | Years | `18` – `81` (clean) | `Normal(39, 11.5)` clipped `[18, 85]`. *Raw defect: 40 invalid (`-5`..`154`).* |
| `tenure` | `int64` | Years | `0` – `10` | Completed years with bank, capped by `age - 18`. |
| `account_open_date` | `date` | `YYYY-MM-DD` | `2015-01-01` – `2025-12-16` | Consistent with `tenure`; `tenure == 0` opens in 2025. |
| `credit_score` | `int64` | Points | `350` – `850` | Correlated with `age`, `tenure`, `estimated_salary`. *Raw defect: 102 null.* |
| `estimated_salary` | `float64` | EUR/year | `13,500` – `165,000` | 3-tier EU mixture (DE ~€48k, FR ~€41k, ES ~€32k). |
| `balance` | `float64` | EUR | `0.00` – `250,000.00` | Zero-inflated savings balance scaled to salary & tenure. *Raw defect: 50 negative.* |
| `products_number` | `int64` | Count | `1`, `2`, `3`, `4` | Driven by `estimated_salary`, `tenure`, `age`. |
| `credit_card` | `int64` | Binary | `0`, `1` | Increases with `credit_score`, `salary`, `products_number`. |
| `active_member` | `int64` | Binary | `0`, `1` | Active account status (~56% active, higher for multi-product). |
| `preferred_channel` | `string` | Category | `Mobile App`, `ATM`, `Branch` | Driven by `age` & `active_member`. *Raw defect: 202 dirty strings.* |
| `last_tx_date` | `date` | `YYYY-MM-DD` | `>= account_open_date` | Derived from latest active tx month in `monthly_behavior`. |
| `churn` | `int64` | Binary | `0`, `1` | **Target (`19.74%` churn)**: next-quarter (Q1 2026) churn outcome. |
| `email_missing_flag` | `int64` | Binary | `0`, `1` | *(Clean only)* `1` if raw `email` was missing before imputation. |

### 3.3 `monthly_behavior_raw.csv` / `monthly_behavior_clean.csv` (9 Columns)

| Column | Type | Unit | Valid Range | Logic / Business Definition |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | `string` | ID | FK to `customers` | Only generated for months `>= account_open_date` month. |
| `year_month` | `string` | `YYYY-MM` | `2025-01` – `2025-12` | Calendar month of activity. |
| `tx_count` | `int64` | Tx / month | `0` – `120` | Total attempted transactions: `Poisson(base_rate × country_seasonality × trajectory × proration)`. |
| `tx_total_amount` | `float64` | EUR / month | `>= 0.00` | Settled volume strictly from **`successful_tx_count = tx_count - failed_tx_count`**. *Raw: 910 null, 340 negative.* |
| `app_login_count` | `int64` | Logins / month | `0` – `150` (clean) | Driven by `active_member` & mobile affinity. *Raw: 1,364 null, 227 outliers.* |
| `mobile_tx_count` | `int64` | Tx / month | `0` – `tx_count` | Multinomial channel split (`mobile + atm + branch == tx_count`). |
| `atm_tx_count` | `int64` | Tx / month | `0` – `tx_count` | ATM transactions in month. |
| `branch_tx_count` | `int64` | Tx / month | `0` – `tx_count` | Physical branch transactions in month. |
| `failed_tx_count` | `int64` | Tx / month | `0` – `tx_count` | `Binomial(tx_count, p_fail)` operational friction indicator. |
| `monthly_inflow` | `float64` | EUR / month | `>= 0.00` | Net salary deposits (~72% gross/12) + EU bonus months (DE Nov, ES Jun/Dec, FR Dec), modulated by engagement trend. |
| `monthly_outflow` | `float64` | EUR / month | `>= 0.00` | `tx_total_amount` + fixed bills + savings drawdown for declining accounts, capped so balance stays `>= 0`. |
| `ending_balance` | `float64` | EUR | `>= 0.00` | Exact recursive balance: `prev_ending_balance + monthly_inflow - monthly_outflow`; `2025-12` matches `customers.balance`. |

### 3.4 `customer_complaints_raw.csv` / `customer_complaints_clean.csv` (10 Columns in Clean)

| Column | Type | Unit | Valid Range / Values | Logic / Business Definition |
| :--- | :--- | :--- | :--- | :--- |
| `ticket_id` | `string` | ID | `TKT-2025-000001` – `006255` | Unique ticket identifier. |
| `customer_id` | `string` | ID | FK to `customers` | Causal monthly arrival driven by dissatisfaction + `failed_tx[m]` & `failed_tx[m-1]`. |
| `complaint_date` | `date` | `YYYY-MM-DD` | `>= account_open_date` | Strictly within arrival month `m` and `<= 2025-12-31`. |
| `complaint_category` | `string` | Category | 6 canonical categories | `App Bug`, `Fee Dispute`, `Card Issue`, `Transfer Delay`, `Account Access`, `Product Terms`. *Raw: 127 dirty.* |
| `support_channel` | `string` | Category | `In-App Chat`, `Phone`, `Email`, `Branch` | Digital-first distribution (45% / 28% / 19% / 8%). |
| `resolution_days` | `float64` | Days | `0` – `35` (or `NaN` if open) | Actual days to resolve for **resolved tickets only** (`is_resolved == 1`, `<= 2025-12-31 - complaint_date`). Strictly `NaN` for `1,213` open tickets. |
| `pending_days` | `float64` | Days | `>= 0` (or `NaN` if resolved) | Elapsed waiting days `(2025-12-31 - complaint_date).days` for **unresolved tickets only** (`is_resolved == 0`). Strictly `NaN` for resolved tickets. |
| `is_resolved` | `int64` | Binary | `0`, `1` | `1` ONLY if resolved on or before `2025-12-31`; `0` if still open at snapshot. |
| `satisfaction_score` | `float64` | Rating (1–5) | `1` – `5` (or `NaN` if open) | Post-resolution CSAT. Imputed for resolved tickets (`0` nulls); strictly `NaN` for `1,213` open tickets. |
| `csat_missing_flag` | `int64` | Binary | `0`, `1` | *(Clean only)* `1` if raw `satisfaction_score` was missing (open ticket or survey skip). |

### 3.5 Derived Columns in `customer_master_clean.csv` (29 Aggregated Columns + 18 Customer Columns = 47)

- **RFM & Volume:** `recency_days`, `active_months_2025`, `full_active_months_2025`, `tx_count_12m`, `successful_tx_12m`, `tx_amount_12m`, `avg_monthly_tx_2025`, `avg_monthly_logins_2025`, `net_cashflow_12m`.
- **Unbiased Full-Year Trends:** `has_sufficient_trend_history` (`1` if `>= 3` full months, else `0`), `tx_trend_slope_12m`, `login_trend_slope_12m`, `balance_trend_slope_12m`, `tx_cv_12m` (`NaN` when `< 3` full months), `tx_h2_vs_h1_ratio`, `tx_q4_vs_q3_ratio`.
- **Channel & Friction:** `mobile_tx_12m`, `atm_tx_12m`, `branch_tx_12m`, `failed_tx_12m`, `mobile_tx_share`, `failed_tx_rate`.
- **Support & Honest N/A Metrics:** `complaints_12m`, `unresolved_complaints_12m`, `has_complaint_12m`, `has_csat_rating`, `avg_resolution_days` (`NaN` if no resolved tickets), `avg_pending_days` (`NaN` if no open tickets), `avg_csat_score` (`NaN` if no rated tickets).

---

## 4. Module 3 — Data Cleaning Audit (Before vs. After)

| Table | Defect Type | Before | After | Cleaning Decision |
| :--- | :--- | :---: | :---: | :--- |
| `customers` | Duplicate `customer_id` | 50 | 0 | Dropped exact duplicates (`10,050` → `10,000`) |
| `customers` | Missing values (`email`, `credit_score`) | 252 | 0 | `email` → placeholder + flag; `credit_score` → median by `country` |
| `customers` | Invalid `age` (`<18` or `>95`) | 40 (`-5`..`154`) | 0 (`18`..`81`) | Imputed with valid median age; enforced `tenure <= age - 18` |
| `customers` | Negative `balance` | 50 (min `-250,000`) | 0 (min `0.00`) | Corrected ETL sign error via `abs(balance)` |
| `customers` | Inconsistent `country` / `preferred_channel` | 102 / 202 | 0 / 0 | Stripped, lowercased & mapped to canonical categories |
| `monthly_behavior` | Duplicate `(customer_id, year_month)` | 453 | 0 | Dropped composite-key duplicates (`113,706` → `113,253`) |
| `monthly_behavior` | Missing `app_login_count` / `tx_total_amount` | 1,364 / 910 | 0 / 0 | Customer median login; `0.00` if `successful_tx==0` else `successful_tx × customer_median_ticket` |
| `monthly_behavior` | Negative `tx_total_amount` | 340 (min `-11,096.32`) | 0 (min `0.00`) | Corrected sign error via `abs(tx_total_amount)` |
| `monthly_behavior` | Outlier `app_login_count` (`>150`) | 227 (max `597`) | 0 (max `116`) | Capped extreme bot/retry spikes at P99 of valid distribution |
| `customer_complaints` | Duplicate `ticket_id` | 49 | 0 | Dropped duplicates (`6,294` → `6,245`) |
| `customer_complaints` | Missing `satisfaction_score` (resolved tickets) | 151 | 0 | Imputed resolved median + `csat_missing_flag`; `1,238` unresolved tickets intentionally stay `NaN` |
| `customer_complaints` | Missing `resolution_days` | 94 | 0 | Imputed median by `is_resolved`, capped at `days_to_snapshot` |
| `customer_complaints` | Inconsistent `complaint_category` | 124 | 0 | Normalized casing & underscores to 6 canonical categories |
| `customer_complaints` | Invalid `resolution_days` (`<0` or `>35`) | 31 (`-5`..`238`) | 0 (`0`..`35`) | Fixed sign via `abs()`, clipped `[0, 35]`, enforced `<= snapshot_date` |

---

## 5. Validation Summary (Key Empirical Checks)

1. **Zero Temporal & Snapshot Leakage:** `0` pre-open transactions/complaints; max resolution date across all resolved tickets is **`2025-12-31`** (of 191 tickets opened `>= 2025-12-20`, 92 remain open with `NaN` CSAT).
2. **Unbiased OLS Trends:** Excluding partial opening months removed new-account upward bias (`mean slope` for `tenure == 0` with `>= 3` full months is `-0.0008` vs `-0.0080` for `tenure > 0`); `287` customers with `< 3` full months are cleanly flagged (`has_sufficient_trend_history = 0`, `NaN` slope).
3. **Honest N/A CSAT:** `3,743` customers have `has_csat_rating = 1` (`avg_csat_score` in `[1.0, 5.0]`, mean `3.76`); `6,257` customers have `has_csat_rating = 0` and `NaN` (never `0.0`).
4. **Monotonic Product Stickiness (Overall Churn `19.74%`):** `1 SP: 28.31%` → `2 SP: 15.99%` → `3 SP: 8.07%` → `4 SP: 3.72%`.
