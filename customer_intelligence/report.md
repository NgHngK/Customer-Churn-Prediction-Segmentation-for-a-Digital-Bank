# Customer Intelligence Report — Final and Synthetic Datasets

One pipeline, run on two datasets of 10,000 customers each. The report section for submission, with method details and figures, is [latex/customer_intelligence.tex](latex/customer_intelligence.tex); this file is the working summary.

| | Final dataset (main) | Synthetic dataset |
|---|---|---|
| Input | `data/final/final_features.csv` | `data/raw_synthetic/customer_master_clean.csv` |
| Profiles and churn label | Kaggle | Simulated |
| Behaviour | Simulated | Simulated |
| Churn label period | Not stated; treated as 1 year | Next quarter |
| ROC-AUC on the test split | 0.888 | 0.759 |
| Mean model score (balanced class weights) | 34.5% | 38.7% |
| Mean churn probability / observed churn | 18.8% / 20.4% | 15.6% / 17.4% |

**Training follows `models/`.** `models_bridge.py` imports the Model team's `preprocess`, `train_kmeans` and `models()` directly, and trains the classifier on the same 80% split with the same balanced class weights. On the final dataset this reproduces their reported test metrics exactly. The synthetic file has no `split` column, so the same stratified split (seed 42) is created for it.

**One step is added after training.** Balanced weights make the scores about twice the real churn rate, so `to_probability` reverses the effect of the weights before CLV is calculated. The ranking and ROC-AUC do not change. Without it, the expected value loss would be 1.8 times (final) and 2.6 times (synthetic) as large. Both values are saved: `churn_score` is the raw model output and `churn_probability` is the corrected one.

**Checks against the churn label use only the 2,000 test customers**, because the model has seen the labels of the other 8,000.

## 0. Executive summary

- **Rank customers by churn × CLV, not by either one alone.** Contacting 20% of customers this way captures 80% (final) and 61% (synthetic) of the value held by customers who actually churned. Churn alone captures 71% and 40%, and CLV alone 39% and 46%.
- **Segments describe customers but should not decide who is contacted.** Contacting the higher-risk segment first is no better than random in either dataset.
- **The campaign pays off in both datasets, with different safety margins.** ROI is 4.31× (final) and 1.79× (synthetic). It breaks even when real save rates reach 19% and 36% of those assumed.
- **Complaints, declining transactions and holding a single product** go with higher churn in both datasets. The effects of Germany, age 41–60 and 3–4 products appear only in the final dataset.

---

## 1. Definitions

### 1.1 CLV

```
annual_margin = 1.5% × balance + 0.25% × tx_amount_12m
              + €40 × (products_number − 1) + €30 × credit_card
              − €25 − €15 × complaints_12m                    (floored at 0)
annual_retention r = (1 − p)^q          (q = 1 for final, 4 for synthetic)
CLV           = Σ_{t=1..5} annual_margin × r^t / 1.1^t
clv_potential = CLV with r = 85%   (the value the bank loses if the customer leaves)
expected_value_loss = p × clv_potential
```

### 1.2 Retention cost and ROI

| Priority level | Action | Contact cost | Incentive | Assumed save rate |
|---|---|---|---|---|
| P1 – Save now | RM call within 7 days + personal offer | €40 | 10% of margin, €20–200 | 30% |
| P2 – Save efficiently | Targeted digital offer | €8 | 5% of margin, €10–60 | 20% |
| P3 – Nurture | Loyalty / engagement journey | €3 | — | 5% |
| P4 – Low touch | Standard communication | €0.5 | — | 0% |

`expected_value_saved = p × save_rate × clv_potential`, `expected_net_benefit = expected_value_saved − retention_cost`, `ROI = (Σ value saved − Σ cost) / Σ cost`.

### 1.3 Assumptions

Interest margin 1.5%, transaction fee 0.25%, €40 per additional product, €30 per card, €25 cost to serve, €15 per complaint, 5-year horizon, 10% discount rate, "healthy" retention 85%, save rates 30/20/5/0%. All of these are **team assumptions** (`src/customer_intelligence/config.py`). ROI depends heavily on them (section 5).

---

## 2. Portfolio KPIs

CLV, value loss and ROI are not directly comparable between datasets: the churn periods and balance levels differ.

| KPI | Final | Synthetic |
|---|---|---|
| Expected churners (Σ p) | 1,881 per year | 1,559 per quarter |
| Average annual margin | €1,216 | €562 |
| Average / total CLV (risk-adjusted) | €2,912 / €29.1M | €910 / €9.10M |
| Expected value loss | €6.63M | €1.85M |
| High-priority customers | 1,981 (20%) | 1,428 (14%) |
| – predicted / observed churn, test customers only | 53.7% / 59.5% | 39.9% / 38.3% |
| Campaign cost | €220.2k | €76.5k |
| Customers expected to be saved | 252 | 124 |
| Expected CLV saved | €1.17M | €214k |
| **Campaign ROI** | **4.31×** | **1.79×** |

| Priority level | Final: customers | Cost | Value saved | ROI | Synthetic: customers | Cost | Value saved | ROI |
|---|---|---|---|---|---|---|---|---|
| P1 – Save now | 527 | €126.5k | €585.1k | 3.63× | 153 | €24.4k | €66.0k | 1.70× |
| P2 – Save efficiently | 1,454 | €93.7k | €583.8k | 5.23× | 1,280 | €52.2k | €147.6k | 1.83× |
| P3 – Nurture | 2,612 | €7.8k | €59.4k | 6.58× | 3,393 | €10.2k | €35.3k | 2.46× |
| P4 – Low touch | 5,407 | €2.7k | €0 | — | 5,174 | €2.6k | €0 | — |

---

## 3. Segments

Both use the Model team's selected configuration (K-Means, 20 features, k = 2), fitted separately. Silhouette is 0.41 (final) and 0.15 (synthetic).

| Metric | Final: Mainstream Active | Final: Dormant | Synthetic: Engaged Core | Synthetic: Light-use |
|---|---|---|---|---|
| Customers | 9,462 (95%) | 538 (5%) | 3,658 (37%) | 6,342 (63%) |
| Days since last transaction | 5.8 | **167.9** | 4.0 | 6.3 |
| Logins / transactions per month | 17.5 / 13.0 | 4.8 / 4.6 | 23.3 / 19.5 | 14.9 / 10.0 |
| Products / balance | 1.53 / €76.3k | 1.49 / €79.2k | **2.58 / €58.2k** | 1.43 / €19.4k |
| Predicted churn | 17.6% | **40.8%** | 8.5% | **19.7%** |
| Average CLV | €2,978 | €1,755 | €1,990 | €286 |
| Share of CLV / value loss | 97% / 89% | 3% / 11% | 80% / 41% | 20% / 59% |
| High-priority customers | 1,768 | 213 | 333 | 1,095 |

- **Final:** the segments separate customers who still transact from those who stopped but left their money in the account.
- **Synthetic:** almost nobody is dormant (7 customers). The segments reflect how deep the relationship is.

Naming rules are in `segment_analysis._persona`.

---

## 4. Churn factors (average predicted churn)

| Factor | Final | Synthetic |
|---|---|---|
| Complaints: none → 3+ | 13.9% → 38.4% | 12.6% → 38.6% |
| CSAT: above 4 → 2 or lower | 11.7% → 38.3% | 14.8% → 25.1% |
| Transactions: stable/rising → declining | 13.5% → 22.9% | 9.9% → 21.0% |
| 1 / 2 products | 25.7% / 7.0% | 21.9% / 13.1% |
| 3 / 4 products | **76.4% / 89.5%** | **6.7% / 3.6%** |
| France / Spain / Germany | 15.0% / 15.6% / **29.7%** | 14.7% / 16.6% / 16.3% |
| Age 31–40 / 41–50 / 51–60 | 11.1% / 31.4% / **50.6%** | 14.9% / 16.4% / 17.4% |

These are patterns in the model's predictions, not proven causes.

---

## 5. Robustness

Share of churners' value captured at 20% of customers contacted, test customers only (95% bootstrap interval):

| Ranking | Final | Synthetic |
|---|---|---|
| **Churn × CLV** | **79.7%** (75.0–83.9) | **61.1%** (53.4–67.2) |
| Churn only | 71.2% (66.6–76.2) | 39.7% (32.9–47.5) |
| CLV only | 38.5% (34.1–43.7) | 45.7% (36.4–53.4) |
| Higher-risk segment first | 23.8% (19.5–28.6) | 16.7% (11.8–21.9) |

In the synthetic dataset, churn alone and CLV alone cannot be separated statistically (difference −15.7 to +7.9 points); churn × CLV is better than both.

Changing one assumption at a time (all customers):

| | Final | Synthetic |
|---|---|---|
| ROI range | 1.66–9.62× | 0.57–4.58× |
| ROI if save rates are halved | 1.66× | 0.57× |
| High-priority list kept, worst case | 94% | 77% (save rates halved); otherwise ≥ 88% |

---

## 6. Top priority customers

Final dataset:

| Rank | Customer ID | Persona | Country | Age | Products | Balance | p churn | Potential CLV | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 15757408 | Mainstream Active Customers | Spain | 38 | 3 | €250.9k | 0.92 | €9,501 | €2,375 |
| 2 | 15599329 | Mainstream Active Customers | France | 49 | 4 | €195.2k | 0.94 | €7,767 | €1,940 |
| 3 | 15609824 | Dormant Customers | France | 41 | 3 | €176.8k | 0.97 | €6,849 | €1,756 |
| 4 | 15721658 | Mainstream Active Customers | Spain | 56 | 2 | €209.8k | 0.84 | €7,933 | €1,752 |
| 5 | 15704442 | Mainstream Active Customers | France | 53 | 4 | €169.4k | 0.95 | €6,932 | €1,744 |

Synthetic dataset:

| Rank | Customer ID | Persona | Country | Age | Products | Balance | p churn | Potential CLV | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | CUST-109717 | Light-use Customers | France | 45 | 1 | €113.2k | 0.77 | €4,196 | €762 |
| 2 | CUST-105261 | Engaged Core Customers | Germany | 39 | 1 | €181.5k | 0.49 | €6,701 | €743 |
| 3 | CUST-102538 | Engaged Core Customers | France | 36 | 2 | €174.3k | 0.50 | €6,557 | €740 |
| 4 | CUST-104298 | Engaged Core Customers | Germany | 26 | 2 | €175.0k | 0.49 | €6,620 | €730 |
| 5 | CUST-108804 | Engaged Core Customers | France | 40 | 1 | €176.7k | 0.48 | €6,493 | €691 |

Full lists: `customer_intelligence/outputs/<merged|synthetic>/high_priority_customers.csv`.

---

## 7. Recommendations

| Group | Action |
|---|---|
| Mainstream Active, high priority (final, 1,768) | RM call for P1; personalised in-app offer for P2 |
| Dormant with a balance (final, 355) | Phone win-back for P1, email/SMS for the rest; resolve past complaints, then a reactivation bonus |
| Engaged Core, high priority (synthetic, 333) | Personal contact as soon as risk rises; loyalty benefits tied to balance and products |
| Light-use, high priority (synthetic, 1,095) | Second-product journey through digital channels; calls only for P1 |
| 3+ complaints (both) | Service recovery before any sales offer |
| Declining transactions (both) | Automatic alert for medium- and high-risk customers |
| Single product (both) | Test a suitable second product |

Where balances are small, as in the synthetic dataset, use digital offers by default because contact costs take more of the benefit. In every case, keep a control group to measure the real save rate, and measure dormant customers separately.

---

## 8. Limitations

1. **Behaviour is simulated in both datasets**, and in the final dataset partly from the churn label. Agreement between them supports the method, not conclusions about real customers.
2. **The churn periods differ** (treated as one year vs one quarter).
3. **Model configurations were selected on the final dataset.** A separate search could improve the synthetic results.
4. **Margins, costs and save rates are team assumptions.** Save rates are the same for dormant and active customers, which is probably optimistic.
5. **80% of customers were used to train the model**, so their scores partly reflect labels it has seen. Only the test results indicate performance on new customers.
6. **The method ranks by risk and value, not by how likely a customer is to respond to an offer.**
