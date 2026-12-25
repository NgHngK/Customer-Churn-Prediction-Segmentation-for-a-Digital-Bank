# Customer Intelligence Report — Final and Synthetic Datasets

One pipeline, run on two datasets of 10,000 customers each. This file is the detailed summary for this module.

| | Final dataset (main) | Synthetic dataset |
|---|---|---|
| Input | `data/final/final_features.csv` | `data/raw_synthetic/customer_master_clean.csv` |
| Profiles and churn label | Kaggle | Simulated |
| Behaviour | Simulated | Simulated |
| Churn label period | Not stated; treated as 1 year | Next quarter |
| ROC-AUC on the test split | 0.891 | 0.769 |
| Mean model score (balanced class weights) | 34.2% | 38.4% |
| Mean churn probability / observed churn | 18.7% / 20.4% | 15.5% / 17.4% |

**Training follows `models/`.** `inputs/models_bridge.py` imports the Model team's `preprocess`, `train_kmeans` and `models()` directly, and trains the classifier on the same 80% split with the same balanced class weights. On the final dataset this reproduces their reported test metrics exactly. The synthetic file has no `split` column, so the same stratified split (seed 42) is created for it.

**One step is added after training.** Balanced weights make the scores about twice the real churn rate, so `to_probability` reverses the effect of the weights before CLV is calculated. The ranking and ROC-AUC do not change. Without it, the expected value loss would be 1.8 times (final) and 2.6 times (synthetic) as large. Both values are saved: `churn_score` is the raw model output and `churn_probability` is the corrected one.

**Checks against the churn label use only the 2,000 test customers**, because the model has seen the labels of the other 8,000.

## 0. Executive summary

- **Rank customers by churn × CLV, not by either one alone.** Contacting 20% of customers this way captures 81% (final) and 60% (synthetic) of the value held by customers who actually churned. Churn alone captures 71% and 39%, and CLV alone 39% and 46%.
- **Segments describe customers but should not decide who is contacted.** Contacting the highest-risk segment first captures 24% of the value at 20% of contacts in both datasets, close to the 20% expected at random.
- **Declining customers are the main opportunity.** They are 26% of customers and 40% of the expected value loss (final), and they still use the account.
- **The campaign pays off in both datasets, with different safety margins.** ROI is 4.30× (final) and 1.78× (synthetic). It breaks even when real save rates reach 19% and 36% of those assumed.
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

Interest margin 1.5%, transaction fee 0.25%, €40 per additional product, €30 per card, €25 cost to serve, €15 per complaint, 5-year horizon, 10% discount rate, "healthy" retention 85%, save rates 30/20/5/0%. All of these are **team assumptions** (`customer_intelligence/config.py`). ROI depends heavily on them (section 5).

---

## 2. Portfolio KPIs

CLV, value loss and ROI are not directly comparable between datasets: the churn periods and balance levels differ.

| KPI | Final | Synthetic |
|---|---|---|
| Expected churners (Σ p) | 1,868 per year | 1,548 per quarter |
| Average annual margin | €1,216 | €562 |
| Average / total CLV (risk-adjusted) | €2,928 / €29.3M | €913 / €9.13M |
| Expected value loss | €6.58M | €1.85M |
| High-priority customers | 1,952 (20%) | 1,426 (14%) |
| – predicted / observed churn, test customers only | 54.2% / 60.6% | 40.2% / 39.1% |
| Campaign cost | €219.6k | €77.0k |
| Customers expected to be saved | 251 | 124 |
| Expected CLV saved | €1.16M | €214k |
| **Campaign ROI** | **4.30×** | **1.78×** |

| Priority level | Final: customers | Cost | Value saved | ROI | Synthetic: customers | Cost | Value saved | ROI |
|---|---|---|---|---|---|---|---|---|
| P1 – Save now | 536 | €128.6k | €583.2k | 3.53× | 161 | €25.6k | €67.8k | 1.65× |
| P2 – Save efficiently | 1,417 | €91.0k | €581.1k | 5.39× | 1,269 | €51.4k | €146.3k | 1.84× |
| P3 – Nurture | 2,608 | €7.8k | €58.5k | 6.48× | 3,365 | €10.1k | €35.2k | 2.49× |
| P4 – Low touch | 5,439 | €2.7k | €0 | — | 5,205 | €2.6k | €0 | — |

---

## 3. Segments

Both use the Model team's selected configuration (K-Means, 13 behavior features, k = 4), fitted separately.

| Final dataset | Engaged Core | Light-use | Declining | Dormant |
|---|---|---|---|---|
| Customers | 2,782 (28%) | 4,034 (40%) | 2,620 (26%) | 564 (6%) |
| Days since last transaction | 3.9 | 4.5 | 9.2 | **162.9** |
| Logins / transactions per month | 27.0 / 20.1 | 14.3 / 10.6 | 12.6 / 9.4 | 4.9 / 4.7 |
| Transaction trend per month | +0.4% | +0.9% | **−5.8%** | −23.8% |
| Complaints in 12 months | 0.82 | 0.47 | **1.10** | 0.69 |
| Predicted churn | 10.9% | 14.1% | 29.2% | **41.0%** |
| Observed churn, test customers | 11.1% | 16.8% | 29.9% | 47.1% |
| Average CLV | €3,691 | €3,050 | €2,177 | €1,775 |
| Share of CLV / value loss | 35% / 18% | 42% / 31% | 19% / **40%** | 3% / 11% |
| High-priority customers | 340 | 577 | 811 | 224 |

| Synthetic dataset | Engaged Core | Engaged Core 2 | Light-use | Declining |
|---|---|---|---|---|
| Customers | 1,454 | 3,334 | 3,313 | 1,899 |
| Logins / transactions per month | 21.6 / 23.6 | 27.0 / 16.6 | 10.4 / 8.5 | 12.6 / 8.7 |
| Predicted churn | 10.2% | 8.4% | 15.0% | 32.7% |
| Share of CLV / value loss | 40% / 21% | 32% / 16% | 24% / 36% | 4% / 27% |

- **Final:** profile and balance are similar across segments. What separates them is how much customers use the account and whether that use is falling.
- **Synthetic:** almost nobody is dormant, so no dormant segment appears. A declining segment with the highest churn appears in both datasets.

Naming rules are in `rules/segments.py`.

---

## 4. Churn factors (average predicted churn)

| Factor | Final | Synthetic |
|---|---|---|
| Complaints: none → 3+ | 13.7% → 38.2% | 12.5% → 38.2% |
| CSAT: above 4 → 2 or lower | 11.6% → 38.4% | 14.9% → 25.2% |
| Transactions: stable/rising → declining | 13.2% → 22.9% | 9.8% → 20.9% |
| 1 / 2 products | 25.5% / 6.9% | 21.8% / 13.1% |
| 3 / 4 products | **75.8% / 86.3%** | **6.5% / 3.3%** |
| France / Spain / Germany | 14.9% / 15.5% / **29.4%** | 14.7% / 16.5% / 16.1% |
| Age 31–40 / 41–50 / 51–60 | 11.0% / 31.4% / **50.4%** | 14.7% / 16.5% / 17.4% |

These are patterns in the model's predictions, not proven causes.

---

## 5. Robustness

Share of churners' value captured at 20% of customers contacted, test customers only (95% bootstrap interval):

| Ranking | Final | Synthetic |
|---|---|---|
| **Churn × CLV** | **80.5%** (76.1–84.4) | **59.7%** (52.3–66.5) |
| Churn only | 70.9% (66.3–76.1) | 39.4% (33.5–47.1) |
| CLV only | 38.5% (34.1–43.7) | 45.7% (36.4–53.4) |
| Highest-risk segment first | 24.4% (20.0–29.2) | 24.1% (18.7–30.9) |

Churn × CLV is better than either one alone in both datasets.

Changing one assumption at a time (all customers):

| | Final | Synthetic |
|---|---|---|
| ROI range | 1.66–9.60× | 0.56–4.56× |
| ROI if save rates are halved | 1.66× | 0.56× |
| High-priority list kept, worst case | 95% | 77% (save rates halved); otherwise ≥ 87% |

---

## 6. Top priority customers

Final dataset:

| Rank | Customer ID | Persona | Country | Age | Products | Balance | p churn | Potential CLV | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 15757408 | Light-use | Spain | 38 | 3 | €250.9k | 0.82 | €9,501 | €2,085 |
| 2 | 15599329 | Engaged Core | France | 49 | 4 | €195.2k | 0.88 | €7,767 | €1,810 |
| 3 | 15721658 | Declining | Spain | 56 | 2 | €209.8k | 0.85 | €7,933 | €1,774 |
| 4 | 15609824 | Dormant | France | 41 | 3 | €176.8k | 0.96 | €6,849 | €1,735 |
| 5 | 15594408 | Light-use | Spain | 48 | 1 | €213.1k | 0.82 | €7,915 | €1,712 |

Synthetic dataset:

| Rank | Customer ID | Persona | Country | Age | Products | Balance | p churn | Potential CLV | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | CUST-108804 | Declining | France | 40 | 1 | €176.7k | 0.54 | €6,493 | €803 |
| 2 | CUST-105261 | Light-use | Germany | 39 | 1 | €181.5k | 0.50 | €6,701 | €767 |
| 3 | CUST-109717 | Declining | France | 45 | 1 | €113.2k | 0.72 | €4,196 | €691 |
| 4 | CUST-104298 | Engaged Core | Germany | 26 | 2 | €175.0k | 0.45 | €6,620 | €650 |
| 5 | CUST-101787 | Declining | France | 38 | 1 | €144.6k | 0.53 | €5,417 | €626 |

Full lists: `customer_intelligence/outputs/<merged|synthetic>/high_priority_customers.csv`.

---

## 7. Recommendations

| Group | Action |
|---|---|
| Declining, high priority (final, 811) | Contact while they still use the account: close open complaints and refund failed payments first, then an offer; RM call for P1 |
| Dormant with a balance (final, 374) | Phone win-back for P1, email/SMS for the rest; resolve past complaints, then a reactivation bonus |
| Light-use, high priority (final, 577) | Second-product journey for single-product customers, salary transfer or cashback for the others; digital channels, calls only for P1 |
| Engaged Core, high priority (final, 340) | Personal contact as soon as risk rises; loyalty benefits tied to balance |
| 3+ complaints (both) | Service recovery before any sales offer |
| Declining transactions (both) | Automatic alert for medium- and high-risk customers |
| Single product (both) | Test a suitable second product |
| 3+ products (both) | Review of current products, no new product |
| Open complaint (both) | Resolve it first; the offer follows after it is closed |

Where balances are small, as in the synthetic dataset, use digital offers by default because contact costs take more of the benefit. In every case, keep a control group to measure the real save rate, and measure dormant customers separately.

---

## 8. Limitations

1. **Behaviour is simulated in both datasets**, and in the final dataset partly from the churn label. Agreement between them supports the method, not conclusions about real customers.
2. **The churn period is an assumption.** Kaggle gives no date. The data team assumes Q1 2026, while CLV treats the probability as yearly in the final dataset. A quarterly reading lowers the risk-adjusted CLV; it does not change priorities, campaign cost or ROI, which use the potential CLV.
3. **Model configurations were selected on the final dataset.** A separate search could improve the synthetic results.
4. **Margins, costs and save rates are team assumptions.** Save rates are the same for dormant and active customers, which is probably optimistic.
5. **80% of customers were used to train the model**, so their scores partly reflect labels it has seen. Only the test results indicate performance on new customers.
6. **The method ranks by risk and value, not by how likely a customer is to respond to an offer.**
