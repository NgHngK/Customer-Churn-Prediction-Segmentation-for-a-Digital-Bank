"""
Export formatted Excel Data Dictionary (`docs/data_dictionary.xlsx`)
for the Standalone Synthetic Digital Bank Dataset.

Sheets:
  1. Overview               — Project metadata & raw/processed table architecture
  2. customers              — customers_raw.csv / customers_clean.csv schema
  3. monthly_behavior       — monthly_behavior_raw.csv / monthly_behavior_clean.csv schema
  4. customer_complaints    — customer_complaints_raw.csv / customer_complaints_clean.csv schema
  5. customer_master_clean  — Derived RFM, trend & complaint columns in master table
  6. Cleaning_Summary       — Documented raw defects & Module 3 cleaning rules
"""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_XLSX = PROJECT_ROOT / "docs" / "data_dictionary.xlsx"

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
ZEBRA_FILL = PatternFill(start_color="F2F6FA", end_color="F2F6FA", fill_type="solid")
TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1F4E78")
BODY_FONT = Font(name="Calibri", size=10.5, color="1A1A1A")
THIN_SIDE = Side(style="thin", color="D0D7DE")
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)


def style_sheet(ws, title: str, headers: list[str], rows: list[list], col_widths: list[int]) -> None:
    ws.views.sheetView[0].showGridLines = True

    # Title row
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    title_cell = ws.cell(row=1, column=1, value=title)
    title_cell.font = TITLE_FONT
    title_cell.alignment = Alignment(vertical="center", horizontal="left")
    ws.row_dimensions[1].height = 28

    # Header row
    header_row = 3
    ws.row_dimensions[header_row].height = 24
    for col_idx, h in enumerate(headers, start=1):
        c = ws.cell(row=header_row, column=col_idx, value=h)
        c.fill = HEADER_FILL
        c.font = HEADER_FONT
        c.alignment = Alignment(vertical="center", horizontal="left", wrap_text=True)
        c.border = CELL_BORDER

    # Data rows
    for r_idx, row_vals in enumerate(rows, start=header_row + 1):
        is_zebra = (r_idx - header_row) % 2 == 0
        for col_idx, val in enumerate(row_vals, start=1):
            c = ws.cell(row=r_idx, column=col_idx, value=val)
            c.font = BODY_FONT
            c.alignment = Alignment(vertical="top", horizontal="left", wrap_text=True)
            c.border = CELL_BORDER
            if is_zebra:
                c.fill = ZEBRA_FILL
        # Estimate row height based on longest text cell
        max_lines = max(
            1,
            max(
                (len(str(v)) // max(col_widths[i] - 3, 10)) + 1
                for i, v in enumerate(row_vals)
            ),
        )
        ws.row_dimensions[r_idx].height = max(20, min(max_lines * 15 + 6, 110))

    for idx, width in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width

    ws.freeze_panes = f"A{header_row + 1}"
    ws.auto_filter.ref = f"A{header_row}:{get_column_letter(len(headers))}{header_row + len(rows)}"


def build_workbook() -> None:
    wb = Workbook()

    # --- Sheet 1: Overview ---
    ws_ov = wb.active
    ws_ov.title = "Overview"
    ov_headers = ["Table / File", "Layer", "Grain", "Rows", "Columns", "Join Key", "Description"]
    ov_rows = [
        ["data/raw/customers_raw.csv", "Raw Synthetic", "1 row / customer (+0.5% dup)", "10,050", "17", "customer_id", "Standalone customer demographics, account profile, channel preference, last_tx_date, churn (with 1-3% raw defects)."],
        ["data/raw/monthly_behavior_raw.csv", "Raw Synthetic", "1 row / customer-month (+0.4% dup)", "120,480", "9", "customer_id, year_month", "12-month (2025-01..2025-12) transactions, spend, app logins, channel split, failed tx (with 1-3% raw defects)."],
        ["data/raw/customer_complaints_raw.csv", "Raw Synthetic", "1 row / support ticket (+0.8% dup)", "6,435", "8", "ticket_id / customer_id", "Customer service tickets, category, channel, resolution days, resolution status, CSAT (with 1-3% raw defects)."],
        ["data/processed/customers_clean.csv", "Processed Clean", "1 row / customer", "10,000", "18", "customer_id", "Deduplicated, standardized & imputed customer table (0 nulls, valid ages & balances)."],
        ["data/processed/monthly_behavior_clean.csv", "Processed Clean", "1 row / customer-month", "120,000", "9", "customer_id, year_month", "Cleaned 12-month behavioral table (0 nulls, capped login outliers, non-negative spend)."],
        ["data/processed/customer_complaints_clean.csv", "Processed Clean", "1 row / support ticket", "6,384", "9", "ticket_id / customer_id", "Cleaned complaint tickets (0 nulls, canonical categories, valid resolution_days)."],
        ["data/processed/customer_master_clean.csv", "Processed Master", "1 row / customer", "10,000", "36", "customer_id", "Analytical Base Table combining clean profile + RFM + Q4/Q3 trend + complaints for EDA & ML."],
    ]
    style_sheet(
        ws_ov,
        "Digital Bank Churn & Segmentation — Standalone Synthetic Data Architecture (SEED=42, Snapshot=2025-12-31)",
        ov_headers,
        ov_rows,
        [38, 16, 28, 10, 10, 22, 58],
    )

    schema_headers = ["Column Name", "Data Type", "Unit", "Valid Range / Allowed Values", "Generation Logic & Business Assumption"]
    schema_widths = [24, 16, 16, 30, 68]

    # --- Sheet 2: customers ---
    ws_cust = wb.create_sheet("customers")
    cust_rows = [
        ["customer_id", "string", "ID", "CUST-100001 .. CUST-110000", "Sequential unique primary key for 10,000 standalone customers."],
        ["full_name", "string", "Text", "Non-empty European name", "Localized Faker (fr_FR, de_DE, es_ES) matching country & gender."],
        ["email", "string", "Email", "Valid email (clean: placeholder if missing)", "ASCII-normalized name + last 3 digits of customer_id + country-specific provider. Raw defect: 150 missing."],
        ["country", "string", "Category", "France, Germany, Spain", "Categorical draw (50% France, 25% Germany, 25% Spain). Raw defect: 100 inconsistent casing/ISO-2 codes."],
        ["gender", "string", "Category", "Male, Female", "Categorical draw (52% Male, 48% Female)."],
        ["age", "int64", "Years", "18 - 85 (clean)", "Truncated Normal(mean=39, sd=11.5) clipped [18, 85]. Raw defect: 40 invalid ages (-5..15, 115..154)."],
        ["tenure", "int64", "Years", "0 - 10", "Uniform integer [0, 10] capped by (age - 18) for logical consistency."],
        ["account_open_date", "date", "YYYY-MM-DD", "2014-12-31 .. 2025-12-01", "SNAPSHOT_DATE - (tenure * 365 + Uniform(0, 364)) days (30..359 days if tenure == 0)."],
        ["credit_score", "int64 (raw: float)", "Points", "350 - 850", "Normal(615 + 0.75*(age-39) + 3.5*tenure + 0.00025*(salary-80k), sd=88) clipped [350, 850]. Raw defect: 100 missing."],
        ["estimated_salary", "float64", "EUR / year", "18,000.00 - 220,000.00", "LogNormal(log(72k), 0.45) scaled by mid-career age curve and country multiplier (DE 1.12, FR 1.00, ES 0.88)."],
        ["balance", "float64", "EUR", "0.00 - 260,000.00 (clean)", "~30% zero-balance transactional accounts; positive balances ~ Normal(70k + 0.35*salary + 1.2k*tenure, 35k). Raw defect: 50 negative."],
        ["products_number", "int64", "Count", "1, 2, 3, 4", "Categorical draw (48% 1, 42% 2, 8% 3, 2% 4). Multi-product (3-4) exhibits higher service friction."],
        ["credit_card", "int64", "Binary", "0 (No), 1 (Yes)", "Logistic draw increasing with credit_score and estimated_salary."],
        ["active_member", "int64", "Binary", "0 (Inactive), 1 (Active)", "Logistic draw (~54% active), slightly higher for 2-product customers."],
        ["preferred_channel", "string", "Category", "Mobile App, ATM, Branch", "Driven by age (<35: ~76% Mobile App; >55: ~28% Mobile, ~36% ATM, ~36% Branch) & active_member (+8% Mobile). Raw defect: 200 dirty strings."],
        ["last_tx_date", "date", "YYYY-MM-DD", "2024-10-01 .. 2025-12-31", "Derived directly from the customer's latest active month in monthly_behavior for exact RFM Recency consistency."],
        ["churn", "int64", "Binary", "0 (Retained), 1 (Churned)", "Target (~15.89% churn). Forward causal logistic model combining demographics, Q4/Q3 tx decline, complaints, failed tx + noise (sd=0.55)."],
        ["email_missing_flag", "int64 (clean only)", "Binary", "0, 1", "Added in Module 3: 1 if raw email was missing before imputation."],
    ]
    style_sheet(ws_cust, "Table 1: customers_raw.csv / customers_clean.csv", schema_headers, cust_rows, schema_widths)

    # --- Sheet 3: monthly_behavior ---
    ws_mon = wb.create_sheet("monthly_behavior")
    mon_rows = [
        ["customer_id", "string", "ID", "CUST-100001 .. CUST-110000", "Foreign key to customers table; 12 monthly rows per customer."],
        ["year_month", "string", "YYYY-MM", "2025-01 .. 2025-12", "Calendar month of aggregated activity."],
        ["tx_count", "int64", "Tx / month", "0 - 120", "Poisson(base_rate * seasonality * trend). Seasonality reflects European retail banking (Jan/Feb 0.88-0.90, Summer 1.05-1.08, Dec 1.18)."],
        ["tx_total_amount", "float64", "EUR / month", ">= 0.00 (clean)", "tx_count * avg_ticket, where base_ticket = 45 + 0.00075*salary + 0.00045*balance x LogNormal(0, 0.28). Raw defects: 960 null, 360 negative."],
        ["app_login_count", "int64 (raw: float)", "Logins / month", "0 - 150 (clean)", "Poisson(base_login * seasonality * trend) driven by active_member and mobile affinity. Raw defects: 1,440 null, 240 outliers (250-600)."],
        ["mobile_tx_count", "int64", "Tx / month", "0 - tx_count", "Multinomial split of tx_count using customer channel probabilities (mobile + atm + branch == tx_count)."],
        ["atm_tx_count", "int64", "Tx / month", "0 - tx_count", "Multinomial split of tx_count for ATM channel."],
        ["branch_tx_count", "int64", "Tx / month", "0 - tx_count", "Multinomial split of tx_count for physical branch channel."],
        ["failed_tx_count", "int64", "Tx / month", "0 - tx_count", "Binomial(tx_count, p_fail), higher for dissatisfied customers and 3-4 product holders."],
    ]
    style_sheet(ws_mon, "Table 2: monthly_behavior_raw.csv / monthly_behavior_clean.csv", schema_headers, mon_rows, schema_widths)

    # --- Sheet 4: customer_complaints ---
    ws_comp = wb.create_sheet("customer_complaints")
    comp_rows = [
        ["ticket_id", "string", "ID", "TKT-2025-000001 .. TKT-2025-006384", "Unique support ticket identifier."],
        ["customer_id", "string", "ID", "CUST-100001 .. CUST-110000", "Foreign key. Annual ticket count ~ Poisson(0.22 + 0.42*max(dissat,0) + 0.30*(products>=3) + min(0.05*failed_tx, 0.35))."],
        ["complaint_date", "date", "YYYY-MM-DD", "2025-01-01 .. 2025-12-31", "Uniform in 2025; Beta(1.5, 1.0) H2-weighted for dissatisfied customers."],
        ["complaint_category", "string", "Category", "App Bug, Fee Dispute, Card Issue, Transfer Delay, Account Access, Product Terms", "Weighted digital banking categories (22%, 24%, 18%, 16%, 12%, 8%). Raw defect: 127 dirty casing/underscore strings."],
        ["support_channel", "string", "Category", "In-App Chat, Phone, Email, Branch", "Digital-first weights (45%, 28%, 19%, 8%)."],
        ["resolution_days", "int64 (raw: float)", "Days", "1 - 35 (clean)", "Gamma handling time; longer for dissatisfied/unresolved tickets. Raw defects: 95 missing, 31 invalid (<0 or 120-240)."],
        ["is_resolved", "int64", "Binary", "0 (Unresolved), 1 (Resolved)", "Logistic draw decreasing with latent dissatisfaction."],
        ["satisfaction_score", "int64 (raw: float)", "Rating (1-5)", "1 - 5", "Post-ticket CSAT negatively correlated with unresolved status & resolution_days + Normal(0, 0.75). Raw defect: 191 missing."],
        ["csat_missing_flag", "int64 (clean only)", "Binary", "0, 1", "Added in Module 3: 1 if customer skipped post-ticket CSAT survey."],
    ]
    style_sheet(ws_comp, "Table 3: customer_complaints_raw.csv / customer_complaints_clean.csv", schema_headers, comp_rows, schema_widths)

    # --- Sheet 5: customer_master_clean derived features ---
    ws_mas = wb.create_sheet("customer_master_derived")
    mas_rows = [
        ["recency_days", "int64", "Days", ">= 0", "RFM Recency: SNAPSHOT_DATE (2025-12-31) minus last_tx_date."],
        ["tx_count_12m", "int64", "Transactions", ">= 0", "RFM Frequency: Total transactions across all 12 months of 2025."],
        ["tx_amount_12m", "float64", "EUR", ">= 0.00", "RFM Monetary: Total EUR transaction volume across 2025."],
        ["avg_monthly_logins_12m", "float64", "Logins / month", ">= 0.00", "Mean monthly Mobile App logins across 12 months."],
        ["mobile_tx_12m", "int64", "Transactions", ">= 0", "Total 12-month Mobile App transactions."],
        ["atm_tx_12m", "int64", "Transactions", ">= 0", "Total 12-month ATM transactions."],
        ["branch_tx_12m", "int64", "Transactions", ">= 0", "Total 12-month Branch transactions."],
        ["failed_tx_12m", "int64", "Transactions", ">= 0", "Total 12-month failed transactions."],
        ["tx_count_q3", "int64", "Transactions", ">= 0", "Total transactions in Q3 2025 (Jul-Sep)."],
        ["tx_count_q4", "int64", "Transactions", ">= 0", "Total transactions in Q4 2025 (Oct-Dec)."],
        ["tx_q4_vs_q3_ratio", "float64", "Ratio", "> 0.00", "(tx_count_q4 + 1) / (tx_count_q3 + 1). Values < 1 indicate declining transaction trend."],
        ["login_q4_vs_q3_ratio", "float64", "Ratio", "> 0.00", "(logins_q4 + 1) / (logins_q3 + 1). Values < 1 indicate declining app engagement."],
        ["complaints_12m", "int64", "Tickets", ">= 0", "Total support tickets opened in 2025 (0 if none)."],
        ["unresolved_complaints_12m", "int64", "Tickets", ">= 0", "Count of tickets with is_resolved == 0."],
        ["avg_resolution_days", "float64", "Days", "0.00 - 35.00", "Mean ticket resolution days (0.00 if customer had no complaints)."],
        ["avg_csat_score", "float64", "Rating (0-5)", "0.00 - 5.00", "Mean post-ticket CSAT score (0.00 if customer had no complaints)."],
        ["mobile_tx_share", "float64", "Proportion", "0.000 - 1.000", "mobile_tx_12m / tx_count_12m (digital channel adoption ratio)."],
        ["failed_tx_rate", "float64", "Proportion", "0.0000 - 1.0000", "failed_tx_12m / tx_count_12m (operational friction ratio)."],
    ]
    style_sheet(
        ws_mas,
        "Table 4: Derived Columns Added in data/processed/customer_master_clean.csv (18 cols + 18 from customers_clean = 36 cols)",
        schema_headers,
        mas_rows,
        schema_widths,
    )

    # --- Sheet 6: Cleaning Summary ---
    ws_cln = wb.create_sheet("Cleaning_Summary")
    cln_headers = ["Raw Table", "Defect Type", "Before Count", "After Count", "Simulated Root Cause", "Module 3 Cleaning Rule"]
    cln_rows = [
        ["customers_raw", "Duplicate customer_id", 50, 0, "Re-run ETL batch", "Drop exact duplicates keeping first record"],
        ["customers_raw", "Invalid age (<18 or >95)", 40, 0, "Birth-date parsing / form error", "Replace with valid median age & cap tenure <= age - 18"],
        ["customers_raw", "Negative balance", 50, 0, "Overdraft / ETL sign glitch", "Fix sign via abs(balance)"],
        ["customers_raw", "Missing email", 150, 0, "Optional onboarding field", "Impute 'unknown@missing.local' + email_missing_flag"],
        ["customers_raw", "Missing credit_score", 100, 0, "Credit bureau API timeout", "Impute median credit_score by country"],
        ["customers_raw", "Inconsistent preferred_channel", 200, 0, "Unstandardized CRM entry", "Strip, lowercase & map to {Mobile App, ATM, Branch}"],
        ["customers_raw", "Inconsistent country", 100, 0, "ISO-2 vs full name mix", "Strip & map {fr, de, es}/uppercase to canonical names"],
        ["monthly_behavior_raw", "Duplicate (customer_id, year_month)", 480, 0, "Duplicate batch ingestion", "Drop duplicates on composite key"],
        ["monthly_behavior_raw", "Missing app_login_count", 1440, 0, "Mobile SDK telemetry drop", "Impute per-customer median (fallback: global median)"],
        ["monthly_behavior_raw", "Missing tx_total_amount", 960, 0, "Nightly settlement timeout", "0.0 if tx_count==0 else tx_count * customer_median_ticket"],
        ["monthly_behavior_raw", "Negative tx_total_amount", 360, 0, "Unreconciled refund sign bug", "Fix sign via abs(tx_total_amount)"],
        ["monthly_behavior_raw", "Outlier app_login_count (>150)", 240, 0, "Auth retry loop / bot spike", "Cap at P99 of valid distribution"],
        ["customer_complaints_raw", "Duplicate ticket_id", 51, 0, "Double-submitted support form", "Drop duplicates on ticket_id"],
        ["customer_complaints_raw", "Missing satisfaction_score", 191, 0, "Customer skipped CSAT survey", "Impute median by is_resolved + csat_missing_flag"],
        ["customer_complaints_raw", "Missing resolution_days", 95, 0, "Open / unclosed ticket", "Impute median by is_resolved"],
        ["customer_complaints_raw", "Inconsistent complaint_category", 127, 0, "Multi-portal free-text mapping", "Normalize casing & underscores to canonical 6 categories"],
        ["customer_complaints_raw", "Invalid resolution_days (<1 or >35)", 31, 0, "Ticket timestamp clock bug", "Fix negative via abs() & clip to [1, 35]"],
    ]
    style_sheet(
        ws_cln,
        "Module 3 — Raw Defects & Before/After Cleaning Audit Log",
        cln_headers,
        cln_rows,
        [24, 30, 14, 14, 30, 52],
    )

    OUTPUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUTPUT_XLSX)
    print(f"Exported Excel Data Dictionary successfully: {OUTPUT_XLSX} ({len(wb.sheetnames)} sheets)")


if __name__ == "__main__":
    build_workbook()
