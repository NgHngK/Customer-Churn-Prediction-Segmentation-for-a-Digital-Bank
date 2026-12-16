# Customer Intelligence Report — Final and Synthetic Datasets

One pipeline, run on two datasets of 10,000 customers each. The report section for submission, with method details and figures, is [latex/customer_intelligence.tex](latex/customer_intelligence.tex); this file is the working summary.

| | Final dataset (main) | Synthetic dataset |
|---|---|---|
| Input | `data/final/final_features.csv` | `data/raw_synthetic/customer_master_clean.csv` |
| Profiles and churn label | Kaggle | Simulated |
| Behaviour | Simulated | Simulated |
| Churn label period | Not stated; treated as 1 year | Next quarter |
| Out-of-fold ROC-AUC | 0.891 | 0.774 |
| Mean predicted / observed churn | 20.2% / 20.4% | 17.2% / 17.4% |

## 0. Executive summary

- **Rank customers by churn × CLV, not by either one alone.** Contacting 20% of customers this way captures 76% (final) and 65% (synthetic) of the value held by customers who actually churned. The second-best rule differs: churn alone in the final dataset, CLV alone in the synthetic one.
- **Segments describe customers but should not decide who is contacted.** In the synthetic dataset, contacting the higher-risk segment first is worse than random.
- **The campaign pays off in both datasets, with different safety margins.** ROI is 4.45× (final) and 1.82× (synthetic). It breaks even when real save rates reach 18% and 35% of those assumed.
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
| Expected churners (Σ p) | 2,020 per year | 1,719 per quarter |
| Average annual margin | €1,216 | €562 |
| Average / total CLV (risk-adjusted) | €2,824 / €28.2M | €824 / €8.24M |
| Expected value loss | €7.06M | €2.05M |
| High-priority customers | 2,065 (21%) | 1,558 (16%) |
| – predicted / observed churn | 56.4% / 58.0% | 41.4% / 40.2% |
| Campaign cost | €229.9k | €85.9k |
| Customers expected to be saved | 270 | 138 |
| Expected CLV saved | €1.25M | €243k |
| **Campaign ROI** | **4.45×** | **1.82×** |

| Priority level | Final: customers | Cost | Value saved | ROI | Synthetic: customers | Cost | Value saved | ROI |
|---|---|---|---|---|---|---|---|---|
| P1 – Save now | 555 | €133.2k | €633.3k | 3.76× | 179 | €29.6k | €83.1k | 1.81× |
| P2 – Save efficiently | 1,511 | €96.7k | €618.5k | 5.39× | 1,386 | €56.4k | €159.5k | 1.83× |
| P3 – Nurture | 2,650 | €8.0k | €63.3k | 6.96× | 3,534 | €10.6k | €38.8k | 2.66× |
| P4 – Low touch | 5,284 | €2.6k | €0 | — | 4,901 | €2.5k | €0 | — |

---

## 3. Segments

Both use the Model team's selected configuration (K-Means, 20 features, k = 2), fitted separately. Silhouette is 0.41 (final) and 0.15 (synthetic).

| Metric | Final: Mainstream Active | Final: Dormant | Synthetic: Engaged Core | Synthetic: Light-use |
|---|---|---|---|---|
| Customers | 9,462 (95%) | 538 (5%) | 3,658 (37%) | 6,342 (63%) |
| Days since last transaction | 5.8 | **167.9** | 4.0 | 6.3 |
| Logins / transactions per month | 17.5 / 13.0 | 4.8 / 4.6 | 23.3 / 19.5 | 14.9 / 10.0 |
| Products / balance | 1.53 / €76.3k | 1.49 / €79.2k | **2.58 / €58.2k** | 1.43 / €19.4k |
| Predicted churn | 18.9% | **43.1%** | 9.9% | **21.4%** |
| Average CLV | €2,890 | €1,665 | €1,801 | €260 |
| Share of CLV / value loss | 97% / 89% | 3% / 11% | 80% / 44% | 20% / 56% |
| High-priority customers | 1,847 | 218 | 392 | 1,166 |

- **Final:** the segments separate customers who still transact from those who stopped but left their money in the account.
- **Synthetic:** almost nobody is dormant (7 customers). The segments reflect how deep the relationship is.

Naming rules are in `segment_analysis._persona`.

---

## 4. Churn factors (average predicted churn)

| Factor | Final | Synthetic |
|---|---|---|
| Complaints: none → 3+ | 15.0% → 40.1% | 13.9% → 41.4% |
| CSAT: above 4 → 2 or lower | 12.9% → 40.9% | 16.3% → 27.1% |
| Transactions: stable/rising → declining | 14.9% → 24.3% | 11.3% → 22.8% |
| 1 / 2 products | 27.3% / 8.0% | 24.0% / 14.5% |
| 3 / 4 products | **80.3% / 91.9%** | **7.5% / 4.3%** |
| France / Spain / Germany | 16.3% / 16.8% / **31.4%** | 16.4% / 18.5% / 17.6% |
| Age 31–40 / 41–50 / 51–60 | 12.0% / 33.4% / **53.5%** | 16.4% / 17.9% / 19.1% |

These are patterns in the model's predictions, not proven causes.

---

## 5. Robustness

Share of churners' value captured at 20% of customers contacted (95% bootstrap interval):

| Ranking | Final | Synthetic |
|---|---|---|
| **Churn × CLV** | **76.1%** (74.1–78.1) | **64.6%** (61.4–67.4) |
| Churn only | 67.7% (65.3–69.7) | 40.3% (37.7–43.8) |
| CLV only | 37.8% (35.5–40.0) | 47.4% (43.9–50.6) |
| Higher-risk segment first | 25.2% (23.3–27.2) | 13.2% (11.4–15.0) |

Changing one assumption at a time:

| | Final | Synthetic |
|---|---|---|
| ROI range | 1.73–9.89× | 0.58–4.64× |
| ROI if save rates are halved | 1.73× | 0.58× |
| High-priority list kept, worst case | 94% | 77% (save rates halved); otherwise ≥ 89% |

---

## 6. Top priority customers

Final dataset:

| Rank | Customer ID | Persona | Country | Age | Products | Balance | p churn | Potential CLV | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 15757408 | Mainstream Active Customers | Spain | 38 | 3 | €250.9k | 0.97 | €9,501 | €2,522 |
| 2 | 15599329 | Mainstream Active Customers | France | 49 | 4 | €195.2k | 0.94 | €7,767 | €1,953 |
| 3 | 15721658 | Mainstream Active Customers | Spain | 56 | 2 | €209.8k | 0.91 | €7,933 | €1,926 |
| 4 | 15704442 | Mainstream Active Customers | France | 53 | 4 | €169.4k | 0.97 | €6,932 | €1,783 |
| 5 | 15609824 | Dormant Customers | France | 41 | 3 | €176.8k | 0.98 | €6,849 | €1,783 |

Synthetic dataset:

| Rank | Customer ID | Persona | Country | Age | Products | Balance | p churn | Potential CLV | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | CUST-105261 | Engaged Core Customers | Germany | 39 | 1 | €181.5k | 0.63 | €6,701 | €1,021 |
| 2 | CUST-101424 | Engaged Core Customers | France | 46 | 1 | €176.9k | 0.55 | €6,572 | €835 |
| 3 | CUST-108332 | Engaged Core Customers | Germany | 48 | 2 | €121.3k | 0.75 | €4,710 | €833 |
| 4 | CUST-102026 | Engaged Core Customers | France | 39 | 2 | €236.4k | 0.39 | €8,852 | €805 |
| 5 | CUST-107688 | Engaged Core Customers | Germany | 47 | 1 | €211.8k | 0.43 | €7,878 | €786 |

Full lists: `customer_intelligence/outputs/<merged|synthetic>/high_priority_customers.csv`.

---

## 7. Recommendations

| Group | Action |
|---|---|
| Mainstream Active, high priority (final, 1,847) | RM call for P1; personalised in-app offer for P2 |
| Dormant with a balance (final, 355) | Phone win-back for P1, email/SMS for the rest; resolve past complaints, then a reactivation bonus |
| Engaged Core, high priority (synthetic, 392) | Personal contact as soon as risk rises; loyalty benefits tied to balance and products |
| Light-use, high priority (synthetic, 1,166) | Second-product journey through digital channels; calls only for P1 |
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
5. **The method ranks by risk and value, not by how likely a customer is to respond to an offer.**
