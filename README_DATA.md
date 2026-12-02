# Digital Bank — Synthetic Data Overview (`feature/data-engineering`)

Bộ dữ liệu tổng hợp hoàn chỉnh (100% standalone, `SEED = 42`) mô phỏng ngân hàng số châu Âu tại **France, Germany, Spain** trong năm **2025** (Snapshot: `2025-12-31`, mục tiêu dự đoán **Churn quý tới — Q1 2026**).

> Toàn bộ phương pháp sinh dữ liệu, giả định của nhóm, định nghĩa Churn, Data Dictionary chi tiết và báo cáo Before/After Data Cleaning đã được gộp gọn trong **1 báo cáo duy nhất**: [`docs/data_engineering_report.md`](docs/data_engineering_report.md).

---

## 1. Cấu trúc file phần Data Engineering

```text
├── data/
│   ├── raw/                                # Dữ liệu thô (~1-3% lỗi mô phỏng cho Module 3)
│   │   ├── customers_raw.csv               # 10,050 dòng x 17 cột (1.30 MB)
│   │   ├── monthly_behavior_raw.csv        # 113,995 dòng x 9 cột (4.81 MB)
│   │   └── customer_complaints_raw.csv     # 4,955 dòng x 8 cột (0.33 MB)
│   └── processed/                          # Dữ liệu sạch (0 nulls, 0 duplicates, 0 lỗi thời gian)
│       ├── customers_clean.csv             # 10,000 dòng x 18 cột (1.30 MB)
│       ├── monthly_behavior_clean.csv      # 113,541 dòng x 9 cột (4.58 MB)
│       ├── customer_complaints_clean.csv   # 4,916 dòng x 9 cột (0.32 MB)
│       └── customer_master_clean.csv       # 10,000 dòng x 39 cột (2.21 MB) — Bảng gộp chính
├── docs/
│   └── data_engineering_report.md          # Báo cáo tổng hợp duy nhất (Method + Data Dict + Cleaning)
└── src/data_engineering/
    ├── generate_synthetic_data.py          # Module 1: Sinh dữ liệu
    └── clean_data.py                       # Module 3: Làm sạch & tạo customer_master_clean.csv
```

---

## 2. Tóm tắt nhanh cho các thành viên

- **Định nghĩa `churn = 1`:** Khách hàng đóng tài khoản hoặc không có bất kỳ giao dịch/đăng nhập nào trong ≥ 90 ngày ở **Q1 2026** (tỷ lệ chung: **`16.19%`**).
- **Thu nhập chuẩn Eurostat (3 phân tầng Thấp / Trung bình / Cao):** Đức ~€48.2k, Pháp ~€40.6k, Tây Ban Nha ~€32.1k.
- **Sản phẩm & Churn hợp lý:** Số sản phẩm tỷ lệ thuận với thu nhập & `tenure`, và càng nhiều sản phẩm tỷ lệ churn càng giảm (`1 SP: 22.4%` → `2 SP: 13.0%` → `3 SP: 7.3%` → `4 SP: 3.1%`).
- **Seasonality riêng từng nước** (FR / DE / ES) & **đảm bảo toàn vẹn thời gian** (0 giao dịch/khiếu nại trước `account_open_date`).
- **Xu hướng cả năm tin cậy:** Dùng độ dốc hồi quy tuyến tính OLS (`tx_trend_slope_12m`, `login_trend_slope_12m`) và độ biến động (`tx_cv_12m`) trên toàn bộ các tháng hoạt động thay vì chỉ trừ cuối năm cho đầu năm.

### Chọn file nào để dùng ngay?
- **EDA & RFM / Train Model (Classification & Segmentation):** dùng `data/processed/customer_master_clean.csv` (10.000 dòng × 39 cột).
- **Phân tích chuỗi thời gian 12 tháng & Seasonality:** dùng `data/processed/monthly_behavior_clean.csv`.
- **Phân tích chi tiết ticket CSKH:** dùng `data/processed/customer_complaints_clean.csv`.

---

## 3. Chạy lại toàn bộ pipeline

```bash
pip install pandas numpy faker
python src/data_engineering/generate_synthetic_data.py
python src/data_engineering/clean_data.py
```
