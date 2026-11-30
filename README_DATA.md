# Digital Bank — Customer Churn Prediction & Segmentation (Data Engineering)

Bộ dữ liệu tổng hợp hoàn chỉnh (100% standalone synthetic data) cho dự án **Business Analytics: Customer Churn Prediction & Segmentation for a Digital Bank**, mô phỏng hệ sinh thái ngân hàng số tại 3 thị trường châu Âu (**France, Germany, Spain**) trong giai đoạn 12 tháng (`2025-01-01` → `2025-12-31`, `SEED = 42`).

---

## 1. Cấu trúc thư mục

```text
BAPRJ/
├── data/
│   ├── raw/                                # Dữ liệu thô (có ~1-3% lỗi hệ thống mô phỏng cho Module 3)
│   │   ├── customers_raw.csv               # 10,050 dòng x 17 cột (1.31 MB)
│   │   ├── monthly_behavior_raw.csv        # 120,480 dòng x 9 cột (5.11 MB)
│   │   └── customer_complaints_raw.csv     # 6,435 dòng x 8 cột (0.44 MB)
│   └── processed/                          # Dữ liệu sạch (0 nulls, 0 duplicates — sẵn sàng cho EDA & ML)
│       ├── customers_clean.csv             # 10,000 dòng x 18 cột (1.30 MB)
│       ├── monthly_behavior_clean.csv      # 120,000 dòng x 9 cột (4.87 MB)
│       ├── customer_complaints_clean.csv   # 6,384 dòng x 9 cột (0.42 MB)
│       └── customer_master_clean.csv       # 10,000 dòng x 36 cột (2.00 MB) — Bảng gộp chính cho team
├── docs/
│   ├── data_dictionary.md                  # Data Dictionary (Markdown)
│   ├── data_dictionary.xlsx                # Data Dictionary (Excel 6 sheets)
│   └── data_cleaning_report.md             # Báo cáo so sánh Before vs. After (Module 3)
├── src/
│   └── data_engineering/
│       ├── generate_synthetic_data.py      # Module 1: Sinh dữ liệu 12 tháng + nhãn churn nhân quả
│       ├── clean_data.py                   # Module 3: Làm sạch, kiểm định & tạo bảng master
│       └── export_data_dictionary_excel.py # Xuất docs/data_dictionary.xlsx
└── README.md
```

---

## 2. Kiến trúc & Quan hệ dữ liệu

Toàn bộ các bảng liên kết với nhau qua khóa chính **`customer_id`** (`CUST-100001` → `CUST-110000`):

```mermaid
erDiagram
    CUSTOMERS ||--|{ MONTHLY_BEHAVIOR : "12 months (2025-01..12)"
    CUSTOMERS ||--o{ CUSTOMER_COMPLAINTS : "0..N tickets in 2025"

    CUSTOMERS {
        string customer_id PK
        string full_name
        string country
        int age
        int tenure
        int credit_score
        float estimated_salary
        float balance
        int products_number
        int active_member
        string preferred_channel
        date last_tx_date
        int churn
    }

    MONTHLY_BEHAVIOR {
        string customer_id FK
        string year_month
        int tx_count
        float tx_total_amount
        int app_login_count
        int mobile_tx_count
        int atm_tx_count
        int branch_tx_count
        int failed_tx_count
    }

    CUSTOMER_COMPLAINTS {
        string ticket_id PK
        string customer_id FK
        date complaint_date
        string complaint_category
        string support_channel
        int resolution_days
        int is_resolved
        int satisfaction_score
    }
```

---

## 3. Dữ liệu chứa những gì?

### A. Tầng Raw (`data/raw/`) — Phục vụ minh chứng Data Cleaning (Module 3)
Gồm 3 bảng dữ liệu thô được tiêm có kiểm soát **1–3% lỗi thực tế** từ hệ thống ngân hàng (40 dòng tuổi bất hợp lý `-5`..`153`, 50 dòng số dư âm, thiếu `email`/`credit_score`/`app_login_count`/`satisfaction_score`, sai format `country`/`preferred_channel`/`complaint_category`, outlier lượt login `250–600`, và bản ghi trùng lặp).

### B. Tầng Clean (`data/processed/`) — Dữ liệu sạch 100% (0 nulls, 0 duplicates)

| Bảng | Quy mô | Nội dung chính |
| :--- | :--- | :--- |
| **`customers_clean.csv`** | 10.000 dòng × 18 cột | Thông tin định danh bản địa hóa (`full_name`, `email`), nhân khẩu học (`country`, `gender`, `age`), hồ sơ tài khoản (`tenure`, `account_open_date`, `credit_score`, `estimated_salary`, `balance`, `products_number`, `credit_card`, `active_member`), kênh ưa thích (`preferred_channel`), ngày giao dịch gần nhất (`last_tx_date`) và biến mục tiêu **`churn`**. |
| **`monthly_behavior_clean.csv`** | 120.000 dòng × 9 cột | Lịch sử giao dịch & tương tác ứng dụng của từng khách hàng theo **12 tháng (`2025-01` → `2025-12`)**: số giao dịch (`tx_count`), tổng tiền giao dịch theo EUR (`tx_total_amount`), số lần đăng nhập app (`app_login_count`), phân bổ giao dịch theo kênh (`mobile_tx_count`, `atm_tx_count`, `branch_tx_count`) và số giao dịch lỗi (`failed_tx_count`). |
| **`customer_complaints_clean.csv`** | 6.384 dòng × 9 cột | Lịch sử ticket CSKH năm 2025: loại lỗi (`App Bug`, `Fee Dispute`, `Card Issue`, `Transfer Delay`, `Account Access`, `Product Terms`), kênh hỗ trợ (`In-App Chat`, `Phone`, `Email`, `Branch`), số ngày xử lý (`resolution_days`), trạng thái giải quyết (`is_resolved`) và điểm hài lòng (`satisfaction_score` 1–5). |
| **`customer_master_clean.csv`** | 10.000 dòng × 36 cột | **Bảng tổng hợp sẵn** nối `customers_clean` với các chỉ số tổng hợp 12 tháng: **RFM** (`recency_days`, `tx_count_12m`, `tx_amount_12m`), **xu hướng Q4 vs. Q3** (`tx_q4_vs_q3_ratio`, `login_q4_vs_q3_ratio`), **CSKH** (`complaints_12m`, `unresolved_complaints_12m`, `avg_resolution_days`, `avg_csat_score`) và hành vi kênh (`mobile_tx_share`, `failed_tx_rate`). |

---

## 4. Tổng quan thống kê bộ dữ liệu (Data Profile)

- **Số lượng khách hàng:** `10.000` (France ~50%, Germany ~25%, Spain ~25%).
- **Độ tuổi hợp lệ (sau làm sạch):** `18` – `85` tuổi (trung bình ~`39,5`).
- **Tỷ lệ rời bỏ (`churn = 1`):** **`15,89%`** (`1.589` khách hàng rời bỏ / `8.411` ở lại) — mất cân bằng lớp thực tế (~5:1).
- **Quy luật nghiệp vụ nổi bật:**
  - **Số sản phẩm:** Nhóm 2 sản phẩm ổn định nhất (`9,57%` churn); nhóm 3–4 sản phẩm có tỷ lệ churn cao (`46,64%` – `50,51%`) do ma sát dịch vụ.
  - **Mức độ hoạt động:** Thành viên không tích cực (`active_member = 0`) có tỷ lệ churn `21,24%`, gần gấp đôi nhóm tích cực (`11,58%`).
  - **Tính mùa vụ & xu hướng:** Giao dịch toàn hệ thống giảm nhẹ đầu năm (T1–T2), tăng mùa hè (T6–T8) và đạt đỉnh cuối năm (T11–T12). Nhóm sắp rời bỏ có xu hướng giảm dần giao dịch từ Q2 → Q4.
  - **Khiếu nại CSKH:** Nhóm rời bỏ có trung bình `1,16` ticket/năm (`64,3%` từng khiếu nại), cao hơn rõ rệt so với nhóm ở lại (`0,54` ticket/năm, `39,9%` từng khiếu nại).

---

## 5. Hướng dẫn sử dụng theo từng vai trò trong nhóm

- **Data Analyst (Module 2 — EDA):** Dùng `customer_master_clean.csv` để phân tích phân phối, tương quan churn và RFM; dùng `monthly_behavior_clean.csv` để vẽ biểu đồ xu hướng 12 tháng & tính mùa vụ.
- **ML Engineer — Classification (Module 4–5):** Dùng `customer_master_clean.csv` (biến mục tiêu `churn`), thực hiện encoding, scaling, xử lý mất cân bằng (SMOTE) và huấn luyện Logistic Regression / Random Forest / XGBoost.
- **ML Engineer — Segmentation (Module 5):** Dùng các đặc trưng hành vi & RFM (`recency_days`, `tx_count_12m`, `tx_amount_12m`, `avg_monthly_logins_12m`, `mobile_tx_share`) để chạy K-Means / Hierarchical Clustering và đặt tên Persona.
- **MLOps Lead (Module 6–7):** Tham chiếu schema & miền giá trị chuẩn trong `docs/data_dictionary.xlsx` để thiết kế FastAPI schema, giao diện tra cứu Streamlit (có sẵn `full_name`, `email`, lịch sử 12 tháng) và thiết lập baseline theo dõi data drift trên Evidently.

---

## 6. Cách chạy lại toàn bộ Data Pipeline

Cài đặt thư viện cần thiết:

```bash
pip install pandas numpy faker openpyxl
```

Chạy lần lượt 3 bước để tái lập 100% bộ dữ liệu và tài liệu:

```bash
# 1. Sinh dữ liệu thô (data/raw/)
python src/data_engineering/generate_synthetic_data.py

# 2. Làm sạch dữ liệu, tạo bảng master (data/processed/) và báo cáo Before/After
python src/data_engineering/clean_data.py

# 3. Xuất Data Dictionary định dạng Excel (docs/data_dictionary.xlsx)
python src/data_engineering/export_data_dictionary_excel.py
```

---

## 7. Tài liệu tham khảo nhanh

- [Data Dictionary (Markdown)](docs/data_dictionary.md)
- [Data Dictionary (Excel — 6 sheets)](docs/data_dictionary.xlsx)
- [Báo cáo Data Cleaning Before vs. After](docs/data_cleaning_report.md)
