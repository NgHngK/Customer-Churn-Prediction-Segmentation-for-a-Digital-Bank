# Digital Bank — Synthetic Data Overview (`feature/data-engineering`)

Bộ dữ liệu tổng hợp hoàn chỉnh (100% standalone, `SEED = 42`) mô phỏng ngân hàng số châu Âu tại **France, Germany, Spain** trong năm **2025** (Snapshot: `2025-12-31`, mục tiêu dự đoán **Churn quý tới — Q1 2026**).

> Toàn bộ phương pháp sinh dữ liệu, giả định của nhóm, định nghĩa Churn, Data Dictionary chi tiết và báo cáo Before/After Data Cleaning nằm trong **1 báo cáo duy nhất**: [`docs/data_engineering_report.md`](docs/data_engineering_report.md).

---

## 1. Cấu trúc file phần Data Engineering

```text
├── data/
│   ├── raw/                                # Dữ liệu thô (~1-3% lỗi mô phỏng cho Module 3)
│   │   ├── customers_raw.csv               # 10,050 dòng x 17 cột (1.30 MB)
│   │   ├── monthly_behavior_raw.csv        # 113,706 dòng x 9 cột (4.78 MB)
│   │   └── customer_complaints_raw.csv     # 6,294 dòng x 8 cột (0.42 MB)
│   └── processed/                          # Dữ liệu sạch (chống leakage, chuẩn hóa, toàn vẹn thời gian)
│       ├── customers_clean.csv             # 10,000 dòng x 18 cột (1.30 MB)
│       ├── monthly_behavior_clean.csv      # 113,253 dòng x 9 cột (4.55 MB)
│       ├── customer_complaints_clean.csv   # 6,245 dòng x 9 cột (0.42 MB)
│       └── customer_master_clean.csv       # 10,000 dòng x 44 cột (2.29 MB) — Bảng gộp chính
├── docs/
│   └── data_engineering_report.md          # Báo cáo tổng hợp duy nhất (Method + Data Dict + Cleaning)
└── src/data_engineering/
    ├── generate_synthetic_data.py          # Module 1: Sinh dữ liệu nhân quả & chống leakage
    └── clean_data.py                       # Module 3: Làm sạch & tạo customer_master_clean.csv
```

---

## 2. Điểm cốt lõi cho các thành viên (v3 — Causal & Leakage-Free)

- **Định nghĩa `churn = 1` (`19.74%`):** Đóng tài khoản hoặc ngủ đông hoàn toàn (≥ 90 ngày không giao dịch/login) trong **Q1 2026**.
- **Thu nhập chuẩn Eurostat (3 phân tầng Thấp / Trung bình / Cao):** Đức ~€48k, Pháp ~€41k, Tây Ban Nha ~€32k.
- **Sản phẩm & Churn hợp lý:** `products_number` tỷ lệ thuận với thu nhập & `tenure`; càng nhiều sản phẩm tỷ lệ churn càng giảm (`1 SP: 28.3%` → `2 SP: 16.0%` → `3 SP: 8.1%` → `4 SP: 3.7%`).
- **RFM chuẩn xác:** `tx_total_amount` chỉ tính trên **giao dịch thành công (`successful_tx_count = tx_count - failed_tx_count`)**.
- **Nhân quả & Chống Leakage thời gian:**
  - Khiếu nại sinh **theo từng tháng** từ `failed_tx` tháng hiện tại & tháng liền trước (nguyên nhân luôn xảy ra trước kết quả).
  - Cắt mốc cứng **`2025-12-31`**: ticket nào chưa kịp giải quyết trước `2025-12-31` có `is_resolved = 0` và `satisfaction_score = NaN`.
- **Xu hướng OLS không bị lệch & CSAT trung thực (`NaN` + Flag):**
  - OLS slope (`tx_trend_slope_12m`, `login_trend_slope_12m`) loại bỏ tháng đầu mở tài khoản không đủ ngày; khách `< 3` tháng đầy đủ để `NaN` kèm cờ `has_sufficient_trend_history = 0`.
  - Khách không có khiếu nại / chưa có đánh giá để `avg_csat_score = NaN` (không gán `0.0`) kèm cờ `has_complaint_12m` và `has_csat_rating`.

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
