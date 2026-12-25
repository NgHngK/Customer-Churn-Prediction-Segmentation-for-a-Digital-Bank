> **Bộ dữ liệu chính của dự án** (khách hàng Kaggle và hành vi tự sinh) nằm ở [`docs/kaggle_behavior_data.md`](docs/kaggle_behavior_data.md). File này mô tả bộ dữ liệu tổng hợp độc lập trước đó, hiện chỉ dùng để kiểm tra lại phương pháp Customer Intelligence. Một số đường dẫn bên dưới thuộc cấu trúc cũ.

# Digital Bank — Synthetic Data Overview (`feature/data-engineering`)

Bộ dữ liệu tổng hợp hoàn chỉnh (100% standalone, `SEED = 42`) mô phỏng ngân hàng số châu Âu tại **France, Germany, Spain** trong năm **2025** (Snapshot: `2025-12-31`, mục tiêu dự đoán **Churn quý tới — Q1 2026**).

> Toàn bộ phương pháp sinh dữ liệu, giả định của nhóm, định nghĩa Churn, Data Dictionary chi tiết và báo cáo Before/After Data Cleaning nằm trong **1 báo cáo duy nhất**: [`docs/data_engineering_report.md`](docs/data_engineering_report.md).

---

## 1. Cấu trúc file phần Data Engineering

```text
├── data/
│   ├── raw/                                # Dữ liệu thô (~1-3% lỗi mô phỏng cho Module 3)
│   │   ├── customers_raw.csv               # 10,050 dòng x 17 cột (1.31 MB)
│   │   ├── monthly_behavior_raw.csv        # 113,706 dòng x 12 cột (7.31 MB)
│   │   └── customer_complaints_raw.csv     # 6,305 dòng x 9 cột (0.43 MB)
│   └── processed/                          # Dữ liệu sạch (chống leakage, chuẩn hóa, kế toán chính xác)
│       ├── customers_clean.csv             # 10,000 dòng x 18 cột (1.30 MB)
│       ├── monthly_behavior_clean.csv      # 113,253 dòng x 12 cột (7.07 MB)
│       ├── customer_complaints_clean.csv   # 6,255 dòng x 10 cột (0.44 MB)
│       └── customer_master_clean.csv       # 10,000 dòng x 47 cột (2.46 MB) — Bảng gộp chính
├── docs/
│   └── data_engineering_report.md          # Báo cáo tổng hợp duy nhất (Method + Data Dict + Cleaning)
└── src/data_engineering/
    ├── generate_synthetic_data.py          # Module 1: Sinh dữ liệu nhân quả & dòng tiền số dư theo tháng
    └── clean_data.py                       # Module 3: Làm sạch & tạo customer_master_clean.csv
```

---

## 2. Điểm cốt lõi cho các thành viên (v4 — Full Financial & Causal)

- **Định nghĩa `churn = 1` (`18.13%`):** Đóng tài khoản hoặc ngủ đông hoàn toàn (≥ 90 ngày không giao dịch/login) trong **Q1 2026**.
- **Thu nhập chuẩn Eurostat (3 phân tầng Thấp / Trung bình / Cao):** Đức ~€48k, Pháp ~€41k, Tây Ban Nha ~€32k.
- **Sản phẩm & Churn hợp lý:** `products_number` tỷ lệ thuận với thu nhập & `tenure`; càng nhiều sản phẩm tỷ lệ churn càng giảm (`1 SP: 25.7%` → `2 SP: 15.1%` → `3 SP: 7.7%` → `4 SP: 3.7%`).
- **Số dư tiến hóa theo tháng (`monthly_inflow`, `monthly_outflow`, `ending_balance`):** Đảm bảo kế toán chính xác `ending_balance[m] = ending_balance[m-1] + inflow - outflow >= 0`, khớp 100% với `customers.balance` tháng 12, bổ sung thêm `balance_trend_slope_12m` và `net_cashflow_12m`.
- **RFM nhất quán 100% trên giao dịch thành công:** Cả `tx_total_amount` lẫn `last_tx_date` đều tính nghiêm ngặt từ `successful_tx_count = tx_count - failed_tx_count`.
- **Khiếu nại nhân quả & Tách bạch `resolution_days` / `pending_days`:**
  - Sinh theo từng tháng từ `failed_tx` tháng hiện tại & tháng liền trước; cắt mốc cứng `2025-12-31`.
  - Ticket đã đóng (`is_resolved = 1`): có `resolution_days`, `pending_days = NaN`.
  - Ticket chưa đóng (`is_resolved = 0`): `resolution_days = NaN`, `satisfaction_score = NaN`, và `pending_days = (2025-12-31 - complaint_date).days`.
- **Xu hướng OLS không bị lệch & CSAT trung thực (`NaN` + Flag):** Loại tháng đầu mở tài khoản không đủ ngày; khách `< 3` tháng đầy đủ để `NaN` kèm `has_sufficient_trend_history = 0`; khách không có khiếu nại/CSAT để `NaN` kèm `has_complaint_12m` & `has_csat_rating`.

### Chọn file nào để dùng ngay?
- **EDA & RFM / Train Model:** `data/processed/customer_master_clean.csv` (`10.000 × 44`, lưu ý xử lý các cột `NaN` có chủ đích kèm cờ `has_*` tương ứng trong pipeline ML).
- **Chuỗi thời gian 12 tháng & Seasonality từng nước:** `data/processed/monthly_behavior_clean.csv`.
- **Chi tiết ticket CSKH:** `data/processed/customer_complaints_clean.csv`.

---

## 3. Chạy lại toàn bộ pipeline

```bash
pip install pandas numpy faker
python src/data_engineering/generate_synthetic_data.py
python src/data_engineering/clean_data.py
```
