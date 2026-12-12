# Báo cáo Customer Intelligence — Kết hợp Churn, Phân khúc và CLV

Chạy lại toàn bộ pipeline:

- Dữ liệu sinh (báo cáo này): `python -m src.customer_intelligence.pipeline`
- Dữ liệu Kaggle thật: `python -m src.customer_intelligence.pipeline --data kaggle`. Kết quả nằm ở [report_kaggle.md](report_kaggle.md); so sánh nhanh ở mục 9.

## 0. Tóm tắt điều hành

- **Tỷ lệ churn quý tới là 17,4%** (1.741/10.000 khách). Mô hình dự báo trung bình 16,8%.
- **Tổng CLV (đã điều chỉnh rủi ro, 5 năm) ≈ €8,84 triệu**, bình quân €884/khách. **Giá trị kỳ vọng bị mất do churn ≈ €1,98 triệu.**
- **Rủi ro và giá trị không nằm cùng một chỗ:**
  - Hai nhóm *Disengaged Single-product Users* và *Dormant Card-holders* chỉ có 33% khách hàng nhưng gánh **43% giá trị kỳ vọng bị mất**, với churn 27–29%.
  - *Affluent Savers* chỉ chiếm 7% khách nhưng nắm **36% tổng CLV**. Churn của nhóm thấp (9,9%), nhưng mỗi khách rời đi là mất rất nhiều giá trị: nhóm này gây 17,7% tổng giá trị bị mất.
- **1.533 khách hàng ưu tiên cao** (P1 + P2, 15% danh mục) có churn thực tế là **40,6%**, gấp 2,3 lần trung bình. Chiến dịch chỉ nhắm vào nhóm này:
  - tốn khoảng **€81,6 nghìn**;
  - kỳ vọng giữ lại khoảng **143 khách**, tương đương **€240 nghìn CLV**;
  - **ROI ≈ 1,9×** (theo các giả định ở mục 2.4).

---

## 1. Dữ liệu đầu vào và cách kết hợp

| Nguồn | File | Nội dung dùng |
|---|---|---|
| Data Engineering | `data/processed/customer_master_clean.csv` | Hồ sơ, số dư, giao dịch 12 tháng, khiếu nại, nhãn `churn` |
| Model – Clustering | `data/processed/customer_segments.csv` | `kmeans_cluster` (k = 8), output của `models/clustering/main.py` |
| Model – Classification | `data/processed/churn_predictions.csv` (*chưa có*) | `churn_probability` |

Pipeline thực hiện các bước sau, mỗi bước là một module trong `src/customer_intelligence/`:

1. `churn_scoring.py`: gắn xác suất churn cho từng khách.
2. `segment_analysis.py`: gắn segment, đặt persona và lập hồ sơ cho từng segment.
3. `clv.py`: tính biên lợi nhuận năm và CLV.
4. `prioritization.py`: chia khách theo tầng rủi ro × tầng giá trị để ra mức ưu tiên.
5. `kpi.py`: tính chi phí giữ chân, giá trị cứu được và ROI.
6. `recommendation.py`: gán chiến lược cho từng persona và hành động cho từng khách.

> ⚠️ **Xác suất churn hiện là baseline tạm thời.** Phần Model chưa xuất file dự đoán churn. Trong lúc chờ, `churn_scoring.py` dùng `HistGradientBoostingClassifier` với dự đoán **out-of-fold 5-fold**, nên không khách nào được chấm điểm bởi mô hình đã thấy nhãn của chính họ. **AUC = 0,771.**
>

---

## 2. Định nghĩa KPI kinh doanh

### 2.1 Tỷ lệ churn

- **Observed churn rate** = số khách có `churn = 1` / tổng số khách. Theo định nghĩa của Data Engineering, `churn = 1` nghĩa là khách đóng tài khoản hoặc ngủ đông ≥ 90 ngày trong Q1/2026.
- **Predicted churn rate** = trung bình `churn_probability`. Đây là chỉ số dùng cho dự báo và phân bổ ngân sách.

### 2.2 Customer Lifetime Value (CLV)

Biên lợi nhuận năm của mỗi khách (EUR/năm, chặn dưới tại 0):

```
annual_margin = 1,5% × balance                 (thu nhập lãi thuần trên tiền gửi)
              + 0,25% × tx_amount_12m          (phí / interchange trên giao dịch thành công)
              + €40 × (products_number − 1)    (doanh thu sản phẩm bổ sung)
              + €30 × credit_card              (phí thẻ + lãi thẻ)
              − €25                            (chi phí phục vụ khách hàng số)
              − €15 × complaints_12m           (chi phí xử lý khiếu nại)
```

Từ biên lợi nhuận năm, tính CLV với chân trời H = 5 năm và chiết khấu d = 10%:

```
annual_retention r = (1 − p_quý)^4     (giả định hazard không đổi)
CLV               = Σ_{t=1..5} annual_margin × r^t / (1 + d)^t
```

Pipeline xuất ba chỉ số giá trị:

| Chỉ số | Ý nghĩa |
|---|---|
| `clv` | CLV đã điều chỉnh rủi ro: giá trị kỳ vọng khi xét đến xác suất churn của chính khách đó |
| `clv_potential` | CLV nếu khách được giữ ở mức "khỏe mạnh" (retention năm 85%): giá trị ngân hàng sẽ mất nếu khách rời đi |
| `expected_value_loss` | `churn_probability × clv_potential`: giá trị kỳ vọng bị mất |

### 2.3 Chi phí giữ chân (Retention cost)

Với mỗi khách: `retention_cost = chi phí liên hệ + ưu đãi`. Ưu đãi được tính bằng một tỷ lệ của `annual_margin` và bị chặn trong khoảng min–max.

| Mức ưu tiên | Kênh / hành động | Chi phí liên hệ | Ưu đãi | Tỷ lệ cứu giả định |
|---|---|---|---|---|
| P1 – Save now | Chuyên viên quan hệ khách hàng (RM) gọi + ưu đãi riêng | €40 | 10% margin, €20–200 | 30% |
| P2 – Save efficiently | Ưu đãi số có mục tiêu | €8 | 5% margin, €10–60 | 20% |
| P3 – Nurture | Hành trình loyalty / engagement | €3 | — | 5% |
| P4 – Low touch | Truyền thông tiêu chuẩn | €0,5 | — | 0% |

Các KPI dẫn xuất:

```
expected_customers_saved = p × save_rate
expected_value_saved     = p × save_rate × clv_potential
expected_net_benefit     = expected_value_saved − retention_cost
cost_per_saved_customer  = Σ retention_cost / Σ expected_customers_saved
campaign_roi             = (Σ expected_value_saved − Σ retention_cost) / Σ retention_cost
```

### 2.4 Giả định

Tất cả tham số dưới đây đều là **giả định của nhóm**, không có trong dữ liệu. Chúng được đặt tập trung trong `src/customer_intelligence/config.py`.

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Biên lãi thuần trên tiền gửi | 1,5% | Mức phổ biến ở ngân hàng bán lẻ khu vực EU |
| Phí trên giao dịch | 0,25% | Interchange cho thẻ ghi nợ / tín dụng tại EU khoảng 0,2–0,3% |
| Doanh thu mỗi sản phẩm thêm / thẻ | €40 / €30 mỗi năm | Giả định |
| Chi phí phục vụ / chi phí mỗi khiếu nại | €25 / €15 | Giả định |
| Chân trời CLV / chiết khấu | 5 năm / 10% | Giả định |
| Retention "khỏe mạnh" | 85%/năm | Giả định |
| Tỷ lệ cứu theo mức ưu tiên | 30 / 20 / 5 / 0% | **Giả định quan trọng nhất**; nên hiệu chỉnh bằng A/B test |

**Lưu ý khi đọc kết quả:**

- Các con số tuyệt đối về CLV và ROI phụ thuộc mạnh vào những giả định trên. **Thứ hạng giữa các segment và giữa các khách hàng ổn định hơn nhiều** so với giá trị tuyệt đối.
- 9,6% khách có `annual_margin = 0`, chủ yếu là tài khoản không có số dư và giao dịch ít.

---

## 3. KPI danh mục

| KPI | Giá trị |
|---|---|
| Số khách hàng | 10.000 |
| Tỷ lệ churn quan sát (Q1/2026) | **17,4%** |
| Tỷ lệ churn dự báo (trung bình p) | 16,8% |
| Biên lợi nhuận năm bình quân | €562 |
| CLV bình quân (điều chỉnh rủi ro) | **€884** |
| Tổng CLV | **€8,84 triệu** |
| CLV tiềm năng bình quân | €1.384 |
| Giá trị kỳ vọng bị mất do churn | **€1,98 triệu** |

So sánh hai phương án chiến dịch giữ chân:

| KPI chiến dịch | Liên hệ mọi tầng (P1–P4) | **Chỉ nhóm ưu tiên cao** |
|---|---|---|
| Số khách được tác động | 10.000 | **1.533** |
| Tổng chi phí giữ chân | €94,6k | €81,6k |
| Chi phí giữ chân / khách | €9,5 | €53,2 |
| Số khách kỳ vọng giữ được | 172,6 | 143,5 |
| Chi phí / khách giữ được | €548 | €569 |
| Giá trị CLV kỳ vọng giữ được | €276k | €240k |
| ROI | 1,92× | **1,94×** |

ROI theo từng mức ưu tiên:

| Mức ưu tiên | Số khách | Churn thực tế | p TB | CLV tiềm năng TB | Giá trị kỳ vọng mất | Chi phí | Giá trị cứu được | ROI |
|---|---|---|---|---|---|---|---|---|
| P1 – Save now | 177 | 42,4% | 0,51 | €3.068 | €281k | €28,4k | €84,4k | 1,97× |
| P2 – Save efficiently | 1.365 | 40,2% | 0,43 | €1.762 | €779k | €53,4k | €155,7k | 1,92× |
| P3 – Nurture | 3.443 | 17,9% | 0,17 | €2.404 | €723k | €10,3k | €36,1k | 2,50× |
| P4 – Low touch | 5.015 | 10,0% | 0,09 | €522 | €192k | €2,5k | €0 | — |

**Nhận xét:**

- Khoảng 86% ngân sách nên dồn vào P1 và P2. Hai nhóm này chiếm **54% giá trị kỳ vọng bị mất** dù chỉ có 15% số khách.
- P3 có ROI cao vì chi phí rất thấp và nhóm này gồm nhiều khách giá trị cao nhưng rủi ro thấp. Tuy vậy, ROI này dựa vào tỷ lệ cứu 5% vốn chưa được kiểm chứng. Nên coi P3 là chương trình nuôi dưỡng chi phí thấp, chưa nên tăng ngân sách cho nhóm này.
- P4 không nên chi thêm ngoài truyền thông tiêu chuẩn.

---

## 4. Phân tích phân khúc và persona

### 4.1 Phương pháp đặt tên persona

Dữ liệu phân khúc lấy từ K-Means k = 8 của phần Model, chạy trên 7 biến: `credit_score`, `tenure`, `balance`, `products_number`, `estimated_salary`, `credit_card`, `active_member`. E-Means cho ra cụm gần như trùng với K-Means.

Persona được gán **bằng quy tắc dựa trên trung bình của từng cụm**, không gán cứng theo số thứ tự cụm. Vì vậy nếu chạy lại clustering và số cụm bị đổi thứ tự, persona vẫn đúng. Các quy tắc được xét lần lượt:

1. Số dư trung bình ≥ 2× trung bình toàn bộ → **Affluent Savers**
2. Thu nhập trung bình ≥ 1,6× trung bình toàn bộ → **Prosperous Professionals**
3. Số sản phẩm ≥ 2,3 và tenure ≥ 6 năm → **Loyal … Veterans** (chia tiếp theo có thẻ tín dụng hay không)
4. Các cụm còn lại, chia theo `active_member` và `credit_card`:
   - Active + có thẻ → **Engaged Card Starters**
   - Active + không thẻ → **Active Basic Users**
   - Inactive + có thẻ → **Dormant Card-holders**
   - Inactive + không thẻ → **Disengaged Single-product Users**

### 4.2 Hồ sơ phân khúc

| Persona (cụm) | Số khách | Tuổi | Tenure | Thu nhập | Số dư | Số SP | Thẻ TD | Active | Giao dịch 12T | Login/tháng | Recency (ngày) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Disengaged Single-product Users (7) | 1.908 (19%) | 37,6 | 3,6 | €32,5k | €22,7k | 1,24 | 0% | 0% | €6,8k | 8,6 | 7,8 |
| Dormant Card-holders (1) | 1.375 (14%) | 38,5 | 3,8 | €38,0k | €27,2k | 1,40 | 100% | 0% | €9,5k | 8,5 | 6,4 |
| Affluent Savers (5) | 670 (7%) | 41,3 | 6,7 | €76,1k | **€148,2k** | 2,98 | 68% | 55% | €36,7k | 18,2 | 4,5 |
| Active Basic Users (4) | 1.808 (18%) | 37,4 | 3,0 | €31,5k | €16,9k | 1,18 | 0% | 100% | €13,4k | 25,2 | 4,8 |
| Engaged Card Starters (0) | 1.322 (13%) | 38,6 | 3,3 | €36,7k | €20,7k | 1,36 | 100% | 100% | €17,3k | 25,1 | 4,3 |
| Prosperous Professionals (3) | 652 (7%) | 40,8 | 3,5 | **€87,7k** | €40,7k | 2,82 | 74% | 70% | €32,7k | 20,1 | 4,7 |
| Loyal Debit-only Veterans (6) | 1.143 (11%) | 42,1 | 7,8 | €40,1k | €34,5k | 2,72 | 0% | 77% | €19,6k | 21,4 | 4,8 |
| Loyal Card-holding Veterans (2) | 1.122 (11%) | 43,3 | 7,9 | €44,0k | €28,8k | 2,95 | 100% | 76% | €23,2k | 20,8 | 4,6 |

### 4.3 Churn × CLV theo phân khúc

| Persona | Churn thực tế | p TB | Margin/năm | CLV TB | % tổng CLV | Giá trị kỳ vọng mất | % giá trị mất | KH ưu tiên cao |
|---|---|---|---|---|---|---|---|---|
| Disengaged Single-product Users | **28,7%** | 0,28 | €339 | €208 | 4,5% | €462k | **23,4%** | 544 |
| Dormant Card-holders | **27,0%** | 0,26 | €443 | €330 | 5,1% | €395k | **20,0%** | 383 |
| Affluent Savers | 9,9% | 0,09 | €2.381 | **€4.778** | **36,2%** | €351k | 17,7% | 109 |
| Active Basic Users | 16,9% | 0,17 | €262 | €290 | 5,9% | €213k | 10,8% | 190 |
| Engaged Card Starters | 17,3% | 0,17 | €364 | €424 | 6,3% | €194k | 9,8% | 157 |
| Prosperous Professionals | 10,4% | 0,10 | €754 | €1.338 | 9,9% | €133k | 6,7% | 83 |
| Loyal Debit-only Veterans | 6,6% | 0,07 | €602 | €1.266 | 16,4% | €122k | 6,2% | 33 |
| Loyal Card-holding Veterans | 6,9% | 0,07 | €564 | €1.235 | 15,7% | €104k | 5,3% | 34 |

**Nhận xét chính:**

1. **Mức độ hoạt động là yếu tố tách churn rõ nhất.** Hai cụm inactive có churn 27–29%, cao hơn hẳn cụm active có hồ sơ tương tự (17%). Recency của hai cụm inactive cũng cao nhất (6–8 ngày) và số lần đăng nhập chỉ bằng một phần ba.
2. **Số sản phẩm và tenure đi kèm churn thấp.** Hai nhóm "Veterans" có tenure gần 8 năm và khoảng 3 sản phẩm, churn chỉ khoảng 7%. Điều này khớp với logic của bộ dữ liệu: churn giảm dần khi số sản phẩm tăng.
3. **Affluent Savers đáng lo dù churn thấp.** Dòng tiền ròng 12 tháng của nhóm này là **−€9,9k mỗi khách**, âm nhiều nhất trong các nhóm. Đây là dấu hiệu khách đang rút dần số dư. Mất một khách thuộc nhóm này tương đương mất khoảng 23 khách thuộc nhóm Disengaged (tính theo CLV).
4. **Thẻ tín dụng không đủ để giữ khách khi họ không hoạt động.** Nhóm Dormant Card-holders có thẻ nhưng churn vẫn gần ngang nhóm Disengaged không có thẻ.

---

## 5. Khách hàng ưu tiên cao

### 5.1 Ma trận Rủi ro × Giá trị

Ngưỡng phân tầng:

- **Rủi ro:** High khi p ≥ 0,35; Medium khi 0,15 ≤ p < 0,35; Low khi p < 0,15.
- **Giá trị:** theo `clv_potential`. High khi ≥ P75 (€1.964); Low khi < P25 (€189); còn lại là Medium.

| Rủi ro \ Giá trị | High | Medium | Low |
|---|---|---|---|
| **High** | **177 → P1** | 882 → P2 | 285 → P3 |
| **Medium** | 483 → P2 | 1.318 → P3 | 636 → P4 |
| **Low** | 1.840 → P3 | 2.800 → P4 | 1.579 → P4 |

**Khách hàng ưu tiên cao** (`is_high_priority = True`) là khách thuộc P1 hoặc P2 **và** có `expected_net_benefit > 0`, tức là giá trị kỳ vọng cứu được lớn hơn chi phí. Có **1.533 khách** thỏa điều kiện; 9 khách P2 bị loại vì chi phí lớn hơn lợi ích. Danh sách được xếp hạng theo `expected_net_benefit` (cột `priority_rank`).

- Churn thực tế của nhóm này là **40,6%**, so với 17,4% của toàn bộ danh mục.
- Theo persona: Disengaged 544, Dormant Card-holders 383, Active Basic 190, Engaged Card Starters 157, Affluent Savers 109, Prosperous Professionals 83, Loyal Veterans 67.

### 5.2 Top 10 khách hàng ưu tiên

| Hạng | Khách hàng | Persona | p churn | CLV tiềm năng | Chi phí giữ | Lợi ích ròng kỳ vọng |
|---|---|---|---|---|---|---|
| 1 | CUST-105261 | Affluent Savers | 0,74 | €6.701 | €240 | €1.247 |
| 2 | CUST-102538 | Affluent Savers | 0,71 | €6.557 | €240 | €1.160 |
| 3 | CUST-103822 | Affluent Savers | 0,63 | €6.793 | €240 | €1.035 |
| 4 | CUST-106796 | Disengaged Single-product Users | 0,70 | €5.345 | €240 | €877 |
| 5 | CUST-108804 | Affluent Savers | 0,57 | €6.493 | €240 | €875 |
| 6 | CUST-108332 | Affluent Savers | 0,75 | €4.710 | €231 | €826 |
| 7 | CUST-101424 | Affluent Savers | 0,52 | €6.572 | €240 | €784 |
| 8 | CUST-108049 | Dormant Card-holders | 0,67 | €4.878 | €238 | €744 |
| 9 | CUST-104356 | Dormant Card-holders | 0,76 | €4.081 | €206 | €720 |
| 10 | CUST-104393 | Dormant Card-holders | 0,62 | €5.170 | €240 | €715 |

Danh sách đầy đủ nằm trong `customer_intelligence/outputs/high_priority_customers.csv`.

---

## 6. Khuyến nghị chiến lược giữ chân theo phân khúc

Các phân khúc được xếp theo tỷ trọng giá trị kỳ vọng bị mất, từ cao xuống thấp.

| Persona | Mục tiêu | Chiến lược | Ưu đãi gợi ý | Kênh | KPI theo dõi |
|---|---|---|---|---|---|
| **Disengaged Single-product Users** | Chặn tình trạng rời bỏ âm thầm ở nhóm churn cao nhất | Kích hoạt lại tự động; khắc phục dịch vụ cho khách từng khiếu nại; khảo sát lý do rời đi | Thưởng kích hoạt nhỏ, miễn phí, onboarding app đơn giản hơn | Email/SMS tự động; chỉ gọi điện với khách CLV cao | Tỷ lệ kích hoạt lại, churn, chi phí / khách giữ được |
| **Dormant Card-holders** | Kích hoạt lại trước khi khách ngủ đông hẳn | Chiến dịch win-back dựa trên chi tiêu thẻ; xử lý các điểm gây khó chịu | Hoàn tiền có thời hạn cho lần chi tiêu thẻ tiếp theo, hoàn phí | Email + SMS; gọi điện cho khách CLV cao | Tỷ lệ kích hoạt lại, số lần đăng nhập, giao dịch/tháng |
| **Affluent Savers** | Bảo vệ nguồn tiền gửi (lớn nhất về lãi thuần) | RM riêng; xem lại lãi suất tiết kiệm; sản phẩm đầu tư / quản lý tài sản; theo dõi dòng tiền ra | Thưởng lãi suất loyalty, nâng hạng thẻ premium, buổi tư vấn tài chính miễn phí | RM gọi + tin nhắn bảo mật trong app | Số dư giữ lại, dòng tiền ròng, số SP/khách |
| **Active Basic Users** | Tăng giá trị từ khách hoạt động nhiều nhưng dùng ít sản phẩm | Engagement số chi phí thấp; công cụ quản lý ngân sách; thẻ tín dụng nhập môn | Thẻ khởi đầu miễn phí, tiết kiệm làm tròn (round-up), miễn phí | Push, thẻ thông báo trong app | Tỷ lệ mở thẻ, giao dịch/tháng, churn |
| **Engaged Card Starters** | Chuyển khách mới đang active thành khách dùng nhiều sản phẩm | Hành trình onboarding; mục tiêu tiết kiệm; gói sản phẩm thứ hai | Ví tiết kiệm thưởng lãi, giảm giá khi dùng SP thứ hai | Nudge trong app, push | Số SP/khách, tăng trưởng số dư |
| **Prosperous Professionals** | Thu hút dòng lương và tăng share of wallet | Ưu đãi chuyển lương về; bán chéo đầu tư / bảo hiểm; hạng premium | Thưởng tiền mặt khi chuyển lương, miễn phí ngoại tệ, dùng thử premium | Ưu đãi cá nhân hóa trong app; RM theo dõi khách CLV cao | Dòng lương về, số SP, CLV |
| **Loyal Debit-only Veterans** | Tăng chi phí chuyển đổi bằng thẻ tín dụng | Bán chéo thẻ tín dụng phê duyệt trước, dựa trên lịch sử dài và điểm tín dụng tốt | Thẻ tín dụng miễn phí năm đầu, hoàn tiền chào mừng | Ưu đãi phê duyệt trước trong app + email | Tỷ lệ mở thẻ, số SP/khách |
| **Loyal Card-holding Veterans** | Ghi nhận lòng trung thành, duy trì tương tác | Chương trình loyalty theo tenure; chương trình giới thiệu | Tăng hoàn tiền thẻ, quà kỷ niệm, thưởng giới thiệu | Truyền thông loyalty qua app/email | Tỷ lệ active, số lượt giới thiệu, NPS/CSAT |

Hành động theo mức ưu tiên được áp dụng thêm vào chiến lược theo persona (cột `recommended_action`):

- **P1:** RM liên hệ trực tiếp trong 7 ngày, kèm ưu đãi riêng.
- **P2:** gửi ưu đãi số có mục tiêu; nếu không có phản hồi thì chuyển sang gọi điện.
- **P3:** đưa vào hành trình loyalty, theo dõi rủi ro hàng tháng.
- **P4:** chỉ dùng truyền thông tiêu chuẩn.

**Ưu tiên triển khai:**

1. Bắt đầu với **177 khách P1**: tốn khoảng €28k, bảo vệ khoảng €281k giá trị kỳ vọng.
2. Chạy song song chiến dịch số cho **P2** (1.356 khách đủ điều kiện), tập trung vào hai nhóm inactive.
3. Mở chương trình theo dõi dòng tiền ra cho **Affluent Savers**.
4. Đặt nhóm đối chứng (hold-out) ngay trong lần chạy đầu để đo tỷ lệ cứu thực tế, rồi cập nhật lại `config.RETENTION_ACTIONS`.

---

## 7. Đầu ra

| File | Nội dung |
|---|---|
| `data/processed/customer_intelligence.csv` | **Dataset Customer Intelligence**: 10.000 dòng × 38 cột, gồm hồ sơ, segment/persona, `churn_probability`, `risk_tier`, `annual_margin`, `clv`, `clv_potential`, `value_tier`, `expected_value_loss`, `priority`, `retention_cost`, `expected_net_benefit`, `is_high_priority`, `priority_rank` và hành động / ưu đãi / kênh khuyến nghị |
| `customer_intelligence/outputs/kpi_summary.csv` | Bảng KPI danh mục và chiến dịch |
| `customer_intelligence/outputs/segment_profiles.csv` | Hồ sơ đầy đủ của 8 segment |
| `customer_intelligence/outputs/segment_recommendations.csv` | Chiến lược theo persona |
| `customer_intelligence/outputs/high_priority_customers.csv` | 1.533 khách ưu tiên cao, đã xếp hạng |
| `customer_intelligence/outputs/priority_summary.csv` | Tổng hợp và ROI theo P1–P4 |

---

## 8. Hạn chế và phần chưa hoàn thành

1. **Chưa có churn probability từ mô hình chính thức.** Nhánh `feature/models` mới có phần clustering, chưa có Logistic Regression / Random Forest / XGBoost hay file dự đoán. Hiện tại báo cáo dùng baseline out-of-fold (AUC 0,771).
   - Khi có `data/processed/churn_predictions.csv`, chỉ cần chạy lại pipeline. **Các con số trong báo cáo này sẽ thay đổi và cần cập nhật lại.**
2. **Không có dữ liệu doanh thu hay chi phí thật.** Biên lợi nhuận, chi phí giữ chân và tỷ lệ cứu đều là giả định (mục 2.4). Giá trị tuyệt đối của CLV và ROI chỉ mang tính minh họa; thứ hạng giữa các segment và khách hàng đáng tin hơn.
3. **Không có dữ liệu chiến dịch hay uplift.** Mô hình hiện ưu tiên theo *xác suất churn × giá trị*, chưa phải theo *khả năng phản hồi với ưu đãi* (uplift modeling). Muốn làm uplift modeling cần dữ liệu thử nghiệm A/B.
4. **CLV ngoại suy từ rủi ro của một quý.** Công thức giả định xác suất churn của Q1 giữ nguyên trong các năm sau (hazard không đổi), nên CLV điều chỉnh rủi ro của nhóm rủi ro cao có thể bị đánh giá thấp.
5. **Phân khúc phụ thuộc vào bộ 7 biến của phần Model.** Các biến hành vi như login, recency hay khiếu nại không nằm trong bộ biến clustering. Chúng chỉ được dùng ở bước lập hồ sơ (profiling).
6. **Số liệu churn không khớp tài liệu.** Dữ liệu hiện tại cho churn 17,4%, trong khi `README_DATA.md` ghi 18,13% và `docs/data_engineering_report.md` ghi 19,74%. Báo cáo này dùng số tính trực tiếp từ dữ liệu; cần báo phần Data Engineering đồng bộ lại tài liệu.

---

## 9. So sánh với bản chạy trên dữ liệu Kaggle thật

Pipeline đã được chạy thêm trên dataset Kaggle gốc (`data/raw/Bank Customer Churn Prediction.csv`), dùng cùng code và cùng giả định kinh doanh. Chi tiết ở [report_kaggle.md](report_kaggle.md).

| Chỉ số | Dữ liệu sinh | Kaggle thật |
|---|---|---|
| Tỷ lệ churn quan sát | 17,4% | 20,4% |
| AUC của baseline churn (out-of-fold) | 0,771 | 0,866 |
| CLV bình quân / tổng CLV | €884 / €8,84 triệu | €2.663 / €26,6 triệu |
| Giá trị kỳ vọng bị mất | €1,98 triệu | €6,87 triệu |
| Số khách ưu tiên cao / churn thực tế của nhóm | 1.533 / 40,6% | 2.086 / 54,2% |
| ROI chiến dịch nhắm nhóm ưu tiên cao | 1,94× | 4,28× |
| Nhóm rủi ro chính | Khách inactive, ít sản phẩm, số dư thấp | Khách có tiền gửi (≈ €100k) nhưng inactive; khách ở Đức; tuổi 41–60 |

**Kết luận chung của cả hai bản:**

- **Mức độ hoạt động (`active_member`) là yếu tố tách churn rõ nhất trong các phân khúc.**
- **Giá trị nằm ở nhóm có số dư cao.** Vì vậy cần ưu tiên theo cả rủi ro lẫn giá trị, không chỉ theo rủi ro.

**Khác biệt:**

- Trong dữ liệu sinh, có nhiều sản phẩm đi kèm churn thấp. Trong Kaggle, có 3–4 sản phẩm lại đi kèm churn 83–100% (một đặc điểm bất thường đã biết của dataset này).
- Kaggle không có dữ liệu giao dịch hay khiếu nại, nên CLV gần như chỉ dựa vào số dư.
