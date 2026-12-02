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

All features in `customers_clean.csv`, `monthly_behavior_clean.csv`, `customer_complaints_clean.csv`, and `customer_master_clean.csv` strictly reflect information available on or before the **snapshot date (`2025-12-31`)**, preventing temporal data leakage.

---

## 2. Data Generation Methodology & Team Assumptions

We built a **100% standalone forward causal generative model** in Python (`NumPy`, `Pandas`, `Faker`) rather than copying static distributions. Below is the rationale for each modeling choice and the explicit separation between **benchmark-grounded parameters** and **team assumptions**:

### 2.1 Methodological Justification

| Component | Method Chosen | Why This Method? | Benchmark vs. Team Assumption |
| :--- | :--- | :--- | :--- |
| **Customer Salaries (`estimated_salary`)** | **3-tier Log-Normal Mixture** (Low 30%, Mid 50%, High 20%) per country, modulated by a career-age curve | A single unimodal distribution fails to capture realistic income inequality (entry-level, middle-class, affluent). Calibrated to **Eurostat 2024–2025 EU annual gross earnings** (Germany ~€48k, France ~€41k, Spain ~€32k) instead of inflated synthetic values. | **Benchmark:** Eurostat country averages.<br>**Assumption:** 30/50/20 tier split & peak earning around age 46. |
| **Product Penetration (`products_number`)** | **Ordered Latent Propensity Model** driven by `log(salary)`, `tenure`, and `age` + Gaussian noise | In retail banking, cross-sell adoption grows with income capacity and length of relationship (`tenure`), not uniformly at random. | **Assumption:** Cutpoints calibrated to ~50% (1 SP), ~29% (2 SP), ~14% (3 SP), ~7% (4 SP). |
| **Account Balance (`balance`)** | **Zero-Inflated Log-Normal** (~25–35% zero-balance transactional accounts; positive balances = `salary × LogNormal` savings multiple increasing with `tenure`) | Digital banks have many salary-pass-through / secondary accounts with near-zero end-of-month balance, alongside primary savers whose wealth scales with income and tenure. | **Assumption:** Zero-balance probability ~32% (higher in FR/ES than DE) and savings ratio ~0.4×–2.5× annual salary. |
| **Country Seasonality** | **Distinct 12-month seasonality curves** per country (`France`, `Germany`, `Spain`) | European retail spending calendars differ materially across countries: **France** (Jan Winter Sales + Jul–Aug *Grandes Vacances* + Dec), **Germany** (Apr Easter + Nov–Dec *Weihnachtsgeld* bonus), **Spain** (Jan *Rebajas* + Apr *Semana Santa* + Jul–Aug *Paga Extra* summer bonus + Dec). | **Benchmark:** EU retail calendar & 13th/14th-month salary norms.<br>**Assumption:** Amplitude multipliers (`0.84`–`1.20`). |
| **Behavioral Trajectories** | **5 Full-Year Archetypes** (`Stable`, `Steady Growth`, `Mid-Year Dip & Recovery`, `Gradual Full-Year Decline`, `Sharp H2 Decline`) + **OLS Linear Slope** | Comparing only Dec vs. Jan or Q4 vs. Q3 is vulnerable to mid-year fluctuations and December seasonality spikes. Fitting an **OLS linear regression slope** (`tx_trend_slope_12m`, `login_trend_slope_12m`) plus **Coefficient of Variation** (`tx_cv_12m`) across all active months robustly measures true direction and stability. | **Assumption:** Archetype weights & H2 ramp curvature; OLS slope normalized by customer mean (`slope / mean`). |
| **Churn Label (`churn`)** | **Forward Causal Logistic Model** (`sigmoid(linear predictor + noise)`) | Guarantees realistic stochastic overlap (no fake 99.9% AUC leakage) and enforces **monotonically decreasing churn with `products_number`** (higher switching cost = stronger retention), alongside negative OLS trend slopes, high volatility, inactivity, and unresolved complaints. | **Assumption:** Target annual/quarterly churn rate ~16% (`16.19%`), logistic weights, noise `sd = 0.55`. |
| **Temporal Integrity** | **Strict Open-Date Gating** (`year_month >= open_month`, partial first-month proration, `complaint_date >= account_open_date`) | Prevents impossible records where customers transact or file complaints before opening their account (`tenure == 0` accounts opened during 2025 have 2–12 active months). | **Hard Business Rule:** 0 pre-open records enforced via automated assertions. |

---

## 3. Data Architecture & Complete Data Dictionary

### 3.1 Table Inventory

| File | Layer | Grain | Rows | Columns | Size |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `data/raw/customers_raw.csv` | Raw | 1 row / customer (+0.5% dup) | 10,050 | 17 | 1.30 MB |
| `data/raw/monthly_behavior_raw.csv` | Raw | 1 row / active customer-month (+0.4% dup) | 113,995 | 9 | 4.81 MB |
| `data/raw/customer_complaints_raw.csv` | Raw | 1 row / ticket (+0.8% dup) | 4,955 | 8 | 0.33 MB |
| `data/processed/customers_clean.csv` | Clean | 1 row / customer | 10,000 | 18 | 1.30 MB |
| `data/processed/monthly_behavior_clean.csv` | Clean | 1 row / active customer-month | 113,541 | 9 | 4.58 MB |
| `data/processed/customer_complaints_clean.csv` | Clean | 1 row / ticket | 4,916 | 9 | 0.32 MB |
| `data/processed/customer_master_clean.csv` | Master | 1 row / customer (analytical base table) | 10,000 | 39 | 2.21 MB |

### 3.2 `customers_raw.csv` / `customers_clean.csv` (18 Columns in Clean)

| Column | Type | Unit | Valid Range / Values | Logic / Business Definition |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | `string` | ID | `CUST-100001` – `CUST-110000` | Primary key across all tables. |
| `full_name` | `string` | Text | Non-empty | Localized `Faker` (`fr_FR`, `de_DE`, `es_ES`) matching `country` & `gender`. |
| `email` | `string` | Email | Valid email / placeholder | ASCII-normalized name + ID suffix + local provider. *Raw defect: 150 null.* |
| `country` | `string` | Category | `France`, `Germany`, `Spain` | 50% FR, 25% DE, 25% ES. *Raw defect: 100 dirty casing/ISO-2 codes.* |
| `gender` | `string` | Category | `Male`, `Female` | 52% Male, 48% Female. |
| `age` | `int64` | Years | `18` – `85` (clean) | `Normal(39, 11.5)` clipped `[18, 85]`. *Raw defect: 40 invalid (`-5`..`151`).* |
| `tenure` | `int64` | Years | `0` – `10` | Completed years with bank, capped by `age - 18`. |
| `account_open_date` | `date` | `YYYY-MM-DD` | `2015-01-01` – `2025-11-30` | Consistent with `tenure`; `tenure == 0` opens in 2025. |
| `credit_score` | `int64` | Points | `350` – `850` | Correlated with `age`, `tenure`, `estimated_salary`. *Raw defect: 100 null.* |
| `estimated_salary` | `float64` | EUR/year | `12,000` – `165,000` | 3-tier EU mixture: DE mean €48.2k, FR €40.6k, ES €32.1k. |
| `balance` | `float64` | EUR | `0.00` – `250,000.00` | Zero-inflated savings balance scaled to salary & tenure. *Raw defect: 50 negative.* |
| `products_number` | `int64` | Count | `1`, `2`, `3`, `4` | Driven by `estimated_salary`, `tenure`, `age`. |
| `credit_card` | `int64` | Binary | `0`, `1` | Increases with `credit_score`, `salary`, `products_number`. |
| `active_member` | `int64` | Binary | `0`, `1` | Active account status (~56% active, higher for multi-product). |
| `preferred_channel` | `string` | Category | `Mobile App`, `ATM`, `Branch` | Driven by `age` & `active_member`. *Raw defect: 201 dirty strings.* |
| `last_tx_date` | `date` | `YYYY-MM-DD` | `>= account_open_date` | Derived from latest active tx month in `monthly_behavior`. |
| `churn` | `int64` | Binary | `0`, `1` | **Target (16.19% churn)**: next-quarter (Q1 2026) churn outcome. |
| `email_missing_flag` | `int64` | Binary | `0`, `1` | *(Clean only)* `1` if raw `email` was missing before imputation. |

### 3.3 `monthly_behavior_raw.csv` / `monthly_behavior_clean.csv` (9 Columns)

| Column | Type | Unit | Valid Range | Logic / Business Definition |
| :--- | :--- | :--- | :--- | :--- |
| `customer_id` | `string` | ID | FK to `customers` | Only generated for months `>= account_open_date` month. |
| `year_month` | `string` | `YYYY-MM` | `2025-01` – `2025-12` | Calendar month of activity. |
| `tx_count` | `int64` | Tx / month | `0` – `120` | `Poisson(base_rate × country_seasonality × trajectory × proration)`. |
| `tx_total_amount` | `float64` | EUR / month | `>= 0.00` | `tx_count × avg_ticket(salary, balance)`. *Raw: 912 null, 341 negative.* |
| `app_login_count` | `int64` | Logins / month | `0` – `150` (clean) | Driven by `active_member` & mobile affinity. *Raw: 1,365 null, 228 outliers.* |
| `mobile_tx_count` | `int64` | Tx / month | `0` – `tx_count` | Multinomial channel split (`mobile + atm + branch == tx_count`). |
| `atm_tx_count` | `int64` | Tx / month | `0` – `tx_count` | ATM transactions in month. |
| `branch_tx_count` | `int64` | Tx / month | `0` – `tx_count` | Physical branch transactions in month. |
| `failed_tx_count` | `int64` | Tx / month | `0` – `tx_count` | `Binomial(tx_count, p_fail)` operational friction indicator. |

### 3.4 `customer_complaints_raw.csv` / `customer_complaints_clean.csv` (9 Columns in Clean)

| Column | Type | Unit | Valid Range / Values | Logic / Business Definition |
| :--- | :--- | :--- | :--- | :--- |
| `ticket_id` | `string` | ID | `TKT-2025-000001` – `004916` | Unique ticket identifier. |
| `customer_id` | `string` | ID | FK to `customers` | Ticket incidence scales with dissatisfaction, failed tx, and active 2025 fraction. |
| `complaint_date` | `date` | `YYYY-MM-DD` | `>= account_open_date` | Strictly on or after account opening date in 2025. |
| `complaint_category` | `string` | Category | `App Bug`, `Fee Dispute`, `Card Issue`, `Transfer Delay`, `Account Access`, `Product Terms` | 6 canonical digital banking categories. *Raw defect: 99 dirty strings.* |
| `support_channel` | `string` | Category | `In-App Chat`, `Phone`, `Email`, `Branch` | Digital-first distribution (45% / 28% / 19% / 8%). |
| `resolution_days` | `int64` | Days | `1` – `35` (clean) | Gamma handling time. *Raw defects: 75 null, 24 invalid (`-5`..`238`).* |
| `is_resolved` | `int64` | Binary | `0`, `1` | Resolution flag (lower for dissatisfied customers). |
| `satisfaction_score` | `int64` | Rating (1–5) | `1` – `5` | Post-ticket CSAT score. *Raw defect: 149 null.* |
| `csat_missing_flag` | `int64` | Binary | `0`, `1` | *(Clean only)* `1` if customer skipped CSAT survey. |

### 3.5 Derived Columns in `customer_master_clean.csv` (21 Aggregated Columns + 18 Customer Columns = 39)

- **RFM & Volume:** `recency_days`, `active_months_2025`, `tx_count_12m`, `tx_amount_12m`, `avg_monthly_tx_2025`, `avg_monthly_logins_2025`.
- **Full-Year Trajectory & Stability:** `tx_trend_slope_12m` (OLS normalized slope), `login_trend_slope_12m` (OLS normalized slope), `tx_cv_12m` (monthly volatility CV), `tx_h2_vs_h1_ratio`, `tx_q4_vs_q3_ratio`.
- **Channel & Friction:** `mobile_tx_12m`, `atm_tx_12m`, `branch_tx_12m`, `failed_tx_12m`, `mobile_tx_share`, `failed_tx_rate`.
- **Support:** `complaints_12m`, `unresolved_complaints_12m`, `avg_resolution_days`, `avg_csat_score`.

---

## 4. Module 3 — Data Cleaning Audit (Before vs. After)

| Table | Defect Type | Before | After | Cleaning Decision |
| :--- | :--- | :---: | :---: | :--- |
| `customers` | Duplicate `customer_id` | 50 | 0 | Dropped exact duplicates keeping first record (`10,050` → `10,000`) |
| `customers` | Missing values (`email`, `credit_score`) | 251 | 0 | `email` → placeholder + flag; `credit_score` → median by `country` |
| `customers` | Invalid `age` (`<18` or `>95`) | 40 (`-5`..`151`) | 0 (`18`..`81`) | Imputed with valid median age; enforced `tenure <= age - 18` |
| `customers` | Negative `balance` | 50 (min `-149,114.69`) | 0 (min `0.00`) | Corrected ETL sign error via `abs(balance)` |
| `customers` | Inconsistent `country` / `preferred_channel` | 100 / 201 | 0 / 0 | Stripped, lowercased & mapped to canonical categories |
| `monthly_behavior` | Duplicate `(customer_id, year_month)` | 454 | 0 | Dropped composite-key duplicates (`113,995` → `113,541`) |
| `monthly_behavior` | Missing `app_login_count` / `tx_total_amount` | 1,365 / 912 | 0 / 0 | Customer median login; `0.00` if `tx_count==0` else `tx_count × customer_median_ticket` |
| `monthly_behavior` | Negative `tx_total_amount` | 341 (min `-8,594.94`) | 0 (min `0.00`) | Corrected sign error via `abs(tx_total_amount)` |
| `monthly_behavior` | Outlier `app_login_count` (`>150`) | 228 (max `596`) | 0 (max `113`) | Capped extreme bot/retry spikes at P99 of valid distribution |
| `customer_complaints` | Duplicate `ticket_id` | 39 | 0 | Dropped duplicates (`4,955` → `4,916`) |
| `customer_complaints` | Missing `satisfaction_score` / `resolution_days` | 149 / 75 | 0 / 0 | Imputed median by `is_resolved` + `csat_missing_flag` |
| `customer_complaints` | Inconsistent `complaint_category` | 99 | 0 | Normalized casing & underscores to 6 canonical categories |
| `customer_complaints` | Invalid `resolution_days` (`<1` or `>35`) | 24 (`-5`..`238`) | 0 (`1`..`35`) | Fixed sign via `abs()` & clipped to `[1, 35]` |
| **All Tables** | **Temporal Integrity (pre-open events)** | **0** | **0** | **Verified by assertions: 0 tx or tickets before `account_open_date`** |

---

## 5. Validation Summary (Key Empirical Checks)

1. **Realistic European Salary Distributions (EUR):**
   - **Germany:** Mean `€48,194`, Median `€43,978` (P10 `€24,426` – P90 `€78,890`)
   - **France:** Mean `€40,602`, Median `€36,598` (P10 `€20,622` – P90 `€66,663`)
   - **Spain:** Mean `€32,088`, Median `€28,396` (P10 `€16,397` – P90 `€54,589`)
2. **Product Stickiness (Higher Products → Higher Income/Tenure & Lower Churn):**
   - `1` product (`5,013` KH): Avg Salary `€32,305`, Avg Tenure `3.15` yrs → Churn **`22.40%`**
   - `2` products (`2,873` KH): Avg Salary `€42,568`, Avg Tenure `5.49` yrs → Churn **`12.98%`**
   - `3` products (`1,379` KH): Avg Salary `€51,335`, Avg Tenure `6.72` yrs → Churn **`7.25%`**
   - `4` products (`735` KH): Avg Salary `€67,348`, Avg Tenure `7.61` yrs → Churn **`3.13%`**
3. **Full-Year OLS Trend & Service Friction Separation:**
   - Retained (`churn = 0`): `tx_trend_slope_12m = +0.0163`, `tx_cv_12m = 0.3074`, `complaints_12m = 0.42`, `unresolved = 0.07`.
   - Churned (`churn = 1`): `tx_trend_slope_12m = -0.0199`, `tx_cv_12m = 0.3664`, `complaints_12m = 0.88`, `unresolved = 0.23`.
