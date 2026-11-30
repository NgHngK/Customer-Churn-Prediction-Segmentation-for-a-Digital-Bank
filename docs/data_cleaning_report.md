# Module 3 — Data Cleaning Report (Before vs. After)

**Pipeline Script:** `src/data_engineering/clean_data.py`  
**Input Directory:** `data/raw/`  
**Output Directory:** `data/processed/`

---

## 1. `customers_raw.csv` -> `customers_clean.csv`

| Quality Metric | Before Cleaning | After Cleaning | Cleaning Action Applied |
| :--- | :---: | :---: | :--- |
| Total Rows | 10,050 | 10,000 | Dropped `50` exact duplicate `customer_id` rows |
| Duplicate `customer_id` | 50 | 0 | Kept first record per `customer_id` |
| Total Missing Values | 250 | 0 | Imputed `email` (`unknown@missing.local` + flag) & `credit_score` (median by `country`) |
| Invalid `age` (`<18` or `>95`) | 40 (range `-5`..`153`) | 0 (range `18`..`81`) | Replaced out-of-range ages with valid median age & enforced `tenure <= age - 18` |
| Negative `balance` | 51 (min `-175,437.38`) | 0 (min `0.00`) | Corrected ETL sign error using `abs(balance)` |
| Inconsistent `country` | 100 | 0 | Standardized whitespace, casing & ISO-2 codes (`fr`/`de`/`es`) |
| Inconsistent `preferred_channel` | 201 | 0 | Standardized to canonical `{Mobile App, ATM, Branch}` |

---

## 2. `monthly_behavior_raw.csv` -> `monthly_behavior_clean.csv`

| Quality Metric | Before Cleaning | After Cleaning | Cleaning Action Applied |
| :--- | :---: | :---: | :--- |
| Total Rows | 120,480 | 120,000 | Dropped `480` duplicate `(customer_id, year_month)` rows |
| Duplicate `(customer_id, year_month)` | 480 | 0 | Kept first record per customer-month |
| Missing `app_login_count` | 1,443 | 0 | Imputed using per-customer median (fallback: global median) |
| Missing `tx_total_amount` | 963 | 0 | Set `0.00` when `tx_count == 0`; else `tx_count * customer_median_ticket` |
| Negative `tx_total_amount` | 360 (min `-13,133.53`) | 0 (min `0.00`) | Corrected sign error via `abs(tx_total_amount)` |
| Outlier `app_login_count` (`>150`) | 241 (max `597`) | 0 (max `104`) | Capped extreme bot/retry spikes at P99 of valid distribution |

---

## 3. `customer_complaints_raw.csv` -> `customer_complaints_clean.csv`

| Quality Metric | Before Cleaning | After Cleaning | Cleaning Action Applied |
| :--- | :---: | :---: | :--- |
| Total Rows | 6,435 | 6,384 | Dropped `51` duplicate `ticket_id` rows |
| Duplicate `ticket_id` | 51 | 0 | Kept first record per `ticket_id` |
| Missing `satisfaction_score` | 194 | 0 | Imputed median by `is_resolved` + added `csat_missing_flag` |
| Missing `resolution_days` | 95 | 0 | Imputed median by `is_resolved` |
| Inconsistent `complaint_category` | 129 | 0 | Normalized casing & underscores to canonical 6 categories |
| Invalid `resolution_days` (`<1` or `>35`) | 31 (range `-5`..`235`) | 0 (range `1`..`35`) | Converted negative values with `abs()` and capped at `[1, 35]` |

---

## 4. Analytical Master Dataset Built

- **`data/processed/customer_master_clean.csv`**: `10,000 rows x 36 columns`, zero missing values, zero duplicates.
- Ready for immediate handoff to **Data Analyst (Module 2 — EDA & RFM)** and **ML Engineers (Modules 4–5 — Feature Engineering, Classification, Segmentation)**.
