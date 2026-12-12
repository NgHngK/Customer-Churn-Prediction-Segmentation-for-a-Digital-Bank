# Báo cáo Customer Intelligence — Bản chạy với dữ liệu Kaggle thật

Chạy lại: `python -m src.customer_intelligence.pipeline --data kaggle`

Dữ liệu: `data/raw/Bank Customer Churn Prediction.csv` (Kaggle *Bank Customer Churn*, 10.000 khách × 12 cột).

Báo cáo này dùng **cùng phương pháp, cùng code và cùng giả định kinh doanh** với bản dữ liệu sinh ([report.md](report.md)). Mục 1 liệt kê những điểm khác do dữ liệu Kaggle ít cột hơn.

---

## 0. Tóm tắt điều hành

- **Tỷ lệ churn là 20,4%** (2.037/10.000 khách). Mô hình dự báo trung bình 20,2%, với **AUC = 0,866**.
- **Tổng CLV (điều chỉnh rủi ro, 5 năm) ≈ €26,6 triệu**, bình quân €2.663/khách. **Giá trị kỳ vọng bị mất do churn ≈ €6,87 triệu.**
  - CLV cao hơn bản dữ liệu sinh khoảng 3 lần, chủ yếu vì số dư trung bình trong Kaggle cao hơn nhiều (€76k so với €34k).
- **Giá trị nằm ở các nhóm có tiền gửi.** Năm cụm có số dư khoảng €100–125k nắm **94% tổng CLV**.
  - Trong đó, ba nhóm *Card-less Depositors*, *New Inactive Depositors* và *Dormant Long-tenure Depositors* chiếm **64% giá trị kỳ vọng bị mất**.
  - Hai nhóm inactive trong số đó có churn **32–34%**.
- **2.086 khách hàng ưu tiên cao** (21% danh mục) có churn thực tế là **54,2%**, gấp 2,7 lần trung bình. Chiến dịch chỉ nhắm vào nhóm này:
  - tốn khoảng **€230 nghìn**;
  - kỳ vọng giữ lại khoảng **267 khách**, tương đương **€1,21 triệu CLV**;
  - **ROI ≈ 4,3×**.
- **Phát hiện quan trọng nhất:** các yếu tố churn mạnh nhất trong Kaggle là **quốc gia (Đức), tuổi 41–60, giới tính và việc có 3–4 sản phẩm**. Không biến nào trong số này nằm trong bộ biến clustering. Vì vậy chiến lược cần kết hợp persona với các yếu tố này (mục 4.4).

---

## 1. Khác biệt so với bản dữ liệu sinh

| Hạng mục | Bản dữ liệu sinh | Bản Kaggle |
|---|---|---|
| Nguồn | `customer_master_clean.csv` (47 cột) | `Bank Customer Churn Prediction.csv` (12 cột, không thiếu giá trị, không trùng ID) |
| Phân khúc | `customer_segments.csv` do phần Model xuất | Chưa có file phân khúc cho Kaggle. Pipeline tự phân cụm **đúng theo cách của `models/clustering`**: StandardScaler trên cùng 7 biến, K-Means k = 8, `random_state = 42`, `n_init = 1` (`data_sources.py`) |
| Xác suất churn | Baseline out-of-fold (AUC 0,771) | Baseline out-of-fold, cùng mô hình (**AUC 0,866**). Sẽ tự dùng `data/processed/churn_predictions_kaggle.csv` nếu phần Model xuất file này |
| Ý nghĩa nhãn `churn` | Rời bỏ trong **Q1/2026** → `retention năm = (1 − p)^4` | Kaggle **không nêu khung thời gian** → coi là churn trong 1 năm, `retention năm = 1 − p` |
| Biên lợi nhuận | Lãi tiền gửi + phí giao dịch + SP + thẻ − chi phí phục vụ − khiếu nại | **Không có giao dịch và khiếu nại** → chỉ còn lãi tiền gửi + SP + thẻ − chi phí phục vụ |
| Persona | Bộ quy tắc cho dữ liệu sinh | **Bộ quy tắc riêng.** Cụm Kaggle tách trước hết theo số dư (≈ 0 hoặc ≈ €110k), nên quy tắc của dữ liệu sinh không áp dụng được |

Các giả định về biên lãi, chi phí, CLV, ngưỡng rủi ro/giá trị và tỷ lệ cứu **giữ nguyên** như mục 2.4 của [report.md](report.md).

---

## 2. KPI danh mục

| KPI | Giá trị |
|---|---|
| Số khách hàng | 10.000 |
| Tỷ lệ churn quan sát | **20,4%** |
| Tỷ lệ churn dự báo (trung bình p) | 20,2% |
| Biên lợi nhuận năm bình quân | €1.165 |
| CLV bình quân (điều chỉnh rủi ro) | **€2.663** |
| Tổng CLV | **€26,6 triệu** |
| CLV tiềm năng bình quân | €2.870 |
| Giá trị kỳ vọng bị mất do churn | **€6,87 triệu** |

Ghi chú: 36,2% khách có số dư bằng 0; 2,5% khách có `annual_margin = 0`.

So sánh hai phương án chiến dịch:

| KPI chiến dịch | Liên hệ mọi tầng (P1–P4) | **Chỉ nhóm ưu tiên cao** |
|---|---|---|
| Số khách được tác động | 10.000 | **2.086** |
| Tổng chi phí giữ chân | €240,3k | €229,5k |
| Chi phí giữ chân / khách | €24,0 | €110,0 |
| Số khách kỳ vọng giữ được | 295,0 | 266,8 |
| Chi phí / khách giữ được | €815 | €860 |
| Giá trị CLV kỳ vọng giữ được | €1,27 triệu | €1,21 triệu |
| ROI | 4,30× | **4,28×** |

ROI theo từng mức ưu tiên:

| Mức ưu tiên | Số khách | Churn thực tế | p TB | CLV tiềm năng TB | Giá trị kỳ vọng mất | Chi phí | Giá trị cứu được | ROI |
|---|---|---|---|---|---|---|---|---|
| P1 – Save now | 545 | 63,5% | 0,67 | €5.573 | €2,04 triệu | €130,4k | €611,3k | 3,69× |
| P2 – Save efficiently | 1.566 | 50,6% | 0,51 | €4.214 | €3,00 triệu | €99,6k | €599,8k | 5,03× |
| P3 – Nurture | 2.547 | 21,3% | 0,20 | €4.145 | €1,23 triệu | €7,6k | €61,7k | 7,07× |
| P4 – Low touch | 5.342 | 6,7% | 0,06 | €1.593 | €0,60 triệu | €2,7k | €0 | — |

**Nhận xét:**

- P1 và P2 chỉ có 21% số khách nhưng chiếm **73% giá trị kỳ vọng bị mất** và 96% ngân sách.
- Chọn chỉ nhóm ưu tiên cao giữ được khoảng 95% giá trị so với liên hệ toàn bộ danh mục, trong khi chỉ tác động 21% số khách.
- ROI cao hơn bản dữ liệu sinh vì số dư lớn hơn (nên CLV lớn hơn), trong khi chi phí giữ chân bị chặn trên ở €240/khách.

---

## 3. Phân khúc và persona

### 3.1 Quy tắc đặt tên persona (bản Kaggle)

Persona được gán theo trung bình của từng cụm (`segment_analysis._persona_kaggle`), không gán cứng theo số thứ tự cụm.

**Nhánh 1 — Số dư cụm ≥ trung bình toàn bộ (nhóm có tiền gửi):**

- Không có thẻ tín dụng → **Card-less Depositors**
- Có thẻ và active, phân tiếp theo thu nhập:
  - Thu nhập ≥ 1,3× trung bình → **Affluent Active Savers**
  - Thu nhập ≤ 0,7× trung bình → **Thrifty Savers**
  - Còn lại → **Engaged Savers** (không có cụm nào rơi vào nhánh này)
- Có thẻ nhưng inactive, phân tiếp theo tenure:
  - Tenure ≥ 1,3× trung bình → **Dormant Long-tenure Depositors**
  - Còn lại → **New Inactive Depositors**

**Nhánh 2 — Số dư thấp (nhóm giao dịch):**

- Không có thẻ → **Debit-only Transactional Users**
- Có thẻ và active → **Engaged Everyday Spenders**
- Có thẻ nhưng inactive → **Inactive Transactional Users**

### 3.2 Hồ sơ phân khúc

| Persona (cụm) | Số khách | Tuổi | Tenure | Điểm TD | Thu nhập | Số dư | Số SP | Thẻ TD | Active |
|---|---|---|---|---|---|---|---|---|---|
| Card-less Depositors (7) | 1.704 (17%) | 39,4 | 4,8 | 654 | €100,9k | €123,6k | 1,27 | 0% | 53% |
| New Inactive Depositors (1) | 1.189 (12%) | 38,8 | **2,6** | 655 | €96,3k | €102,7k | 1,22 | 100% | **0%** |
| Dormant Long-tenure Depositors (4) | 1.144 (11%) | 38,7 | **7,7** | 637 | €105,7k | €106,3k | 1,23 | 100% | **0%** |
| Thrifty Savers (6) | 1.165 (12%) | 40,2 | 5,0 | 652 | **€48,5k** | €114,3k | 1,28 | 100% | 100% |
| Affluent Active Savers (0) | 1.116 (11%) | 38,9 | 4,7 | 655 | **€151,7k** | €115,8k | 1,35 | 100% | 100% |
| Inactive Transactional Users (2) | 1.115 (11%) | 36,5 | 5,2 | 649 | €100,5k | €19,1k | 2,14 | 100% | 0% |
| Debit-only Transactional Users (3) | 1.241 (12%) | 38,7 | 5,0 | 648 | €101,1k | €15,2k | 1,89 | 0% | 52% |
| Engaged Everyday Spenders (5) | 1.326 (13%) | 39,8 | 5,2 | 652 | €98,3k | €6,1k | 1,92 | 100% | 100% |

### 3.3 Churn × CLV theo phân khúc

| Persona | Churn thực tế | p TB | Margin/năm | CLV TB | % tổng CLV | Giá trị kỳ vọng mất | % giá trị mất | KH ưu tiên cao |
|---|---|---|---|---|---|---|---|---|
| Card-less Depositors | 22,6% | 0,23 | €1.839 | €4.242 | **27,1%** | €1,75 triệu | **25,4%** | 519 |
| New Inactive Depositors | **33,9%** | 0,33 | €1.554 | €3.081 | 13,8% | €1,36 triệu | **19,7%** | 417 |
| Dormant Long-tenure Depositors | **31,5%** | 0,31 | €1.609 | €3.227 | 13,9% | €1,31 triệu | **19,1%** | 416 |
| Thrifty Savers | 15,1% | 0,16 | €1.730 | €4.569 | 20,0% | €0,76 triệu | 11,1% | 227 |
| Affluent Active Savers | 15,6% | 0,15 | €1.756 | **€4.695** | 19,7% | €0,73 triệu | 10,6% | 201 |
| Inactive Transactional Users | 16,1% | 0,16 | €337 | €502 | 2,1% | €0,49 triệu | 7,1% | 145 |
| Debit-only Transactional Users | 18,4% | 0,18 | €244 | €464 | 2,2% | €0,30 triệu | 4,4% | 91 |
| Engaged Everyday Spenders | 10,0% | 0,10 | €133 | €264 | 1,3% | €0,18 triệu | 2,6% | 70 |

### 3.4 Nhận xét chính

1. **Khách có tiền gửi nhưng không hoạt động là nhóm rủi ro lớn nhất.** Hai cụm *New Inactive Depositors* và *Dormant Long-tenure Depositors* có số dư khoảng €100k, không active, và churn 32–34%. Đây là mức churn cao nhất trong 8 cụm.
   - Ở nhóm khách mới (tenure 2,6 năm), vấn đề nằm ở giai đoạn đầu: khách gửi tiền nhưng chưa thực sự dùng ngân hàng.
   - Ở nhóm lâu năm (tenure 7,7 năm), khách "nguội" dần.
2. **Trong cùng mức số dư, active giảm gần một nửa churn.** Các nhóm depositors active (*Thrifty* và *Affluent Active Savers*) có churn khoảng 15%, so với 32–34% ở các nhóm inactive.
3. **Thu nhập không phân biệt được rủi ro.** *Thrifty Savers* (thu nhập €48k) và *Affluent Active Savers* (€152k) có churn gần như bằng nhau, khoảng 15%. Trong Kaggle, `estimated_salary` gần như phân bố đều và không liên quan đến churn.
4. **Nhóm có số dư thấp có giá trị thấp.** Ba cụm giao dịch chỉ nắm 5,6% tổng CLV. Với nhóm này, nên dùng các kênh tự động chi phí thấp.

### 3.5 Các yếu tố churn nằm ngoài bộ biến phân cụm

Bảng dưới đây ghi tỷ lệ churn thực tế và tỷ lệ khách được xếp ưu tiên cao trong từng nhóm.

| Yếu tố | Churn thực tế | Tỷ lệ là khách ưu tiên cao |
|---|---|---|
| Đức / Pháp / Tây Ban Nha | **32,4%** / 16,2% / 16,7% | 44,5% / 12,6% / 13,6% |
| Tuổi 41–50 / 51–60 / ≤ 30 | **34,0%** / **56,2%** / 7,5% | 40,6% / 56,2% / 5,7% |
| Nữ / Nam | 25,1% / 16,5% | 26,5% / 16,2% |
| 1 / 2 / 3 / 4 sản phẩm | 27,7% / **7,6%** / **82,7%** / **100%** | 29,8% / 6,0% / 89,5% / 100% |

- Trong 2.086 khách ưu tiên cao, **53,5% ở Đức** và **66,6% ở độ tuổi 41–60**.
- Bộ 7 biến phân cụm của phần Model không gồm tuổi, quốc gia hay giới tính. Vì vậy persona Kaggle giải thích được giá trị (số dư) và mức tương tác, nhưng **không phản ánh được các yếu tố nhân khẩu học** quyết định churn.
- Churn 83–100% ở khách có 3–4 sản phẩm là một đặc điểm bất thường đã biết của dataset Kaggle này. Không nên suy ra rằng "bán thêm sản phẩm làm tăng churn".

---

## 4. Khách hàng ưu tiên cao

### 4.1 Ma trận Rủi ro × Giá trị

Ngưỡng giữ nguyên như bản dữ liệu sinh:

- **Rủi ro:** High khi p ≥ 0,35; Medium khi 0,15 ≤ p < 0,35; Low khi p < 0,15.
- **Giá trị:** theo `clv_potential`. High khi ≥ P75 (€4.743); Low khi < P25 (€111); còn lại là Medium.

| Rủi ro \ Giá trị | High | Medium | Low |
|---|---|---|---|
| **High** | **545 → P1** | 997 → P2 | 357 → P3 |
| **Medium** | 569 → P2 | 804 → P3 | 349 → P4 |
| **Low** | 1.386 → P3 | 4.052 → P4 | 941 → P4 |

**Khách ưu tiên cao** = P1/P2 có `expected_net_benefit > 0`. Có **2.086 khách** thỏa điều kiện (545 P1 và 1.541 P2; 25 khách P2 bị loại vì chi phí lớn hơn lợi ích). Churn thực tế của nhóm này là **54,2%**.

### 4.2 Top 10 khách hàng ưu tiên

| Hạng | Customer ID | Persona | Nước | Tuổi | p churn | CLV tiềm năng | Chi phí giữ | Lợi ích ròng kỳ vọng |
|---|---|---|---|---|---|---|---|---|
| 1 | 15757408 | Card-less Depositors | Spain | 38 | 0,97 | €9.406 | €240 | €2.509 |
| 2 | 15599329 | Debit-only Transactional Users | France | 49 | 1,00 | €7.448 | €240 | €1.989 |
| 3 | 15620570 | New Inactive Depositors | France | 43 | 0,91 | €7.492 | €240 | €1.805 |
| 4 | 15793688 | Dormant Long-tenure Depositors | France | 50 | 0,91 | €7.439 | €240 | €1.791 |
| 5 | 15654562 | Inactive Transactional Users | Spain | 45 | 1,00 | €6.740 | €240 | €1.775 |
| 6 | 15715622 | Card-less Depositors | France | 57 | 0,75 | €8.747 | €240 | €1.735 |
| 7 | 15704442 | Engaged Everyday Spenders | France | 53 | 1,00 | €6.567 | €240 | €1.726 |
| 8 | 15609824 | Inactive Transactional Users | France | 41 | 0,96 | €6.744 | €240 | €1.708 |
| 9 | 15721460 | Card-less Depositors | France | 60 | 0,94 | €6.798 | €240 | €1.685 |
| 10 | 15594408 | New Inactive Depositors | Spain | 48 | 0,81 | €7.888 | €240 | €1.680 |

Một số khách thuộc cụm "giá trị thấp" vẫn lọt top 10, ví dụ hạng 2, 5, 7 và 8. Lý do là cụm chỉ phản ánh mức trung bình: từng khách trong cụm vẫn có thể có số dư cao. Xếp hạng ưu tiên tính theo từng khách hàng, không theo cụm.

Danh sách đầy đủ nằm trong `customer_intelligence/outputs/kaggle/high_priority_customers.csv`.

---

## 5. Khuyến nghị chiến lược giữ chân (bản Kaggle)

Các phân khúc được xếp theo tỷ trọng giá trị kỳ vọng bị mất, từ cao xuống thấp.

| Persona | Mục tiêu | Chiến lược | Ưu đãi gợi ý | Kênh |
|---|---|---|---|---|
| **Card-less Depositors** | Tăng chi phí chuyển đổi cho khách gửi tiền nhưng không có thẻ | Bán chéo thẻ tín dụng phê duyệt trước; tạo thói quen chi tiêu qua thẻ | Thẻ miễn phí năm đầu, hoàn tiền chào mừng | Ưu đãi trong app + email |
| **New Inactive Depositors** | Kích hoạt khách mới đã gửi tiền nhưng chưa sử dụng dịch vụ | Onboarding giai đoạn đầu; gọi điện chào mừng; hành trình kích hoạt 90 ngày | Hoàn tiền khi kích hoạt, thưởng lãi nếu ở lại 12 tháng | Gọi điện cho khách số dư lớn + email/app |
| **Dormant Long-tenure Depositors** | Kéo lại khách lâu năm đang "nguội" dần | Ghi nhận lòng trung thành; xem lại lãi suất; buổi rà soát quan hệ với RM | Thưởng lãi kỷ niệm, hoàn phí, nâng hạng premium | RM gọi, thư/email |
| **Thrifty Savers** | Giữ khách tiết kiệm có số dư lớn so với thu nhập | Lãi suất tiết kiệm cạnh tranh; công cụ tiết kiệm theo mục tiêu; minh bạch phí | Thưởng tiền gửi kỳ hạn, cam kết miễn phí tài khoản | Ưu đãi qua app/email |
| **Affluent Active Savers** | Bảo vệ số dư của khách thu nhập cao đang gắn bó | Hạng premium/private; bán chéo đầu tư | Thưởng lãi loyalty, nâng hạng thẻ, tư vấn tài chính | RM + tin nhắn bảo mật trong app |
| **Inactive Transactional Users** | Kích hoạt lại với chi phí thấp | Hành trình win-back tự động | Hoàn tiền có thời hạn khi dùng thẻ | Email/SMS tự động |
| **Debit-only Transactional Users** | Thêm sản phẩm thứ hai | Bán chéo thẻ nhập môn qua kênh số | Thẻ khởi đầu miễn phí | Push, email |
| **Engaged Everyday Spenders** | Biến khách chi tiêu thành khách gửi tiền | Ưu đãi chuyển lương; sản phẩm tiết kiệm | Tiết kiệm làm tròn (round-up), thưởng khi chuyển lương | Push, thông báo trong app |

**Chiến lược bổ sung cho các yếu tố nằm ngoài phân khúc** (rút ra từ mục 3.5):

1. **Đức:** churn ở đây gấp đôi Pháp và Tây Ban Nha, và Đức chiếm hơn một nửa danh sách ưu tiên cao. Nên điều tra nguyên nhân riêng của thị trường này (giá, cạnh tranh, dịch vụ) và lập ngân sách giữ chân riêng cho Đức.
2. **Tuổi 41–60:** churn 34–56%. Nên có gói sản phẩm theo giai đoạn cuộc đời (hưu trí, đầu tư, bảo hiểm) và tư vấn của RM cho nhóm này.
3. **Khách có 3–4 sản phẩm:** churn 83–100%. Cần rà soát trải nghiệm của nhóm này (phí chồng chéo, bán chéo không phù hợp). **Không nên đẩy bán chéo thêm** cho đến khi hiểu rõ nguyên nhân.
4. **Ưu tiên triển khai:**
   - Bắt đầu với 545 khách P1: tốn khoảng €130k, bảo vệ khoảng €2,04 triệu giá trị kỳ vọng.
   - Sau đó chạy chiến dịch số cho P2.
   - Đặt nhóm đối chứng (hold-out) để đo tỷ lệ cứu thực tế.

---

## 6. Đầu ra

| File | Nội dung |
|---|---|
| `data/processed/customer_intelligence_kaggle.csv` | Dataset Customer Intelligence bản Kaggle (10.000 × 33 cột; không có các cột giao dịch/khiếu nại) |
| `customer_intelligence/outputs/kaggle/kpi_summary.csv` | KPI danh mục và chiến dịch |
| `customer_intelligence/outputs/kaggle/segment_profiles.csv` | Hồ sơ 8 segment |
| `customer_intelligence/outputs/kaggle/segment_recommendations.csv` | Chiến lược theo persona |
| `customer_intelligence/outputs/kaggle/high_priority_customers.csv` | 2.086 khách ưu tiên cao, đã xếp hạng |
| `customer_intelligence/outputs/kaggle/priority_summary.csv` | Tổng hợp và ROI theo P1–P4 |

---

## 7. Hạn chế của bản Kaggle

1. **Phân khúc do pipeline tự chạy, không phải do phần Model xuất.** Phương pháp giống hệt `models/clustering`, nhưng phần Model nên xác nhận lại hoặc xuất file phân khúc chính thức cho Kaggle.
2. **Xác suất churn vẫn là baseline** (AUC 0,866). Pipeline sẽ tự dùng `churn_predictions_kaggle.csv` khi phần Model có file này.
3. **Nhãn churn không có khung thời gian.** Báo cáo coi đây là churn trong 1 năm. Nếu hiểu theo nghĩa khác, CLV điều chỉnh rủi ro sẽ thay đổi; tuy vậy `clv_potential` và thứ hạng ưu tiên không bị ảnh hưởng.
4. **CLV thiếu thu nhập từ giao dịch và chi phí khiếu nại**, vì Kaggle không có các dữ liệu này. Vì thế CLV gần như chỉ phụ thuộc vào số dư.
5. **Giả định kinh doanh giữ nguyên như bản dữ liệu sinh** (biên lãi 1,5%, tỷ lệ cứu 30/20/5/0%, …) và chưa được hiệu chỉnh cho thị trường hay thời kỳ của dataset Kaggle.
6. **File Kaggle đang nằm trong `.gitignore`**, nên người khác trong nhóm cần tự đặt file vào `data/raw/` trước khi chạy.
