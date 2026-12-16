# Customer Intelligence Report - Processed (Master Clean) Dataset

> **Archived.** This report uses the earlier fully synthetic dataset (`data/processed/customer_master_clean.csv`), which the new data in `data/final/` replaces. The current pipeline no longer supports it. See [report.md](report.md) for current results.

## 0. Executive summary

- **The predicted churn rate for Q1/2026 is 17.2%**, i.e. about **1,721 customers** are expected to leave.
- **Total CLV (risk-adjusted, 5 years) ≈ €8.29M**, an average of €829 per customer. **Expected value loss from churn ≈ €2.02M.**
- **Two behavioural segments**:
  - *Engaged Digital Users* (56% of customers): predicted churn 11.2%, holding **76% of total CLV**.
  - *Disengaged Low-activity Users* (44% of customers): predicted churn **24.8%**, carrying **59% of the expected value loss** while holding only 24% of CLV.
- **Risk differs more sharply between the two segments than in the merged version.** Only 3.6% of Engaged customers are in the high-risk tier, compared with 24.5% of Disengaged customers. Of the 1,566 high-priority customers, 76% are Disengaged.
- **1,566 high-priority customers** (16% of the portfolio) have an average predicted churn probability of **41.0%**, 2.4 times the average. A campaign targeting only this group:
  - costs about **€84.7k**;
  - is expected to retain about **137 customers**, worth **€236k in CLV**;
  - **ROI ≈ 1.8×** (under the assumptions in section 2).
- **The main risk factors in this dataset are behaviour and product relationship**, not demographics:
  - complaints (3+ complaints: 41.6%);
  - declining transactions (22.9%, vs 11.7% when transactions are rising);
  - holding only 1 product (24.1%, vs 4.3% with 4 products).

  Country, age and gender make almost no difference.

---

## 1. Portfolio KPIs

| KPI | Value |
|---|---|
| Customers | 10,000 |
| Predicted churn rate Q1/2026 (mean p) | **17.2%** |
| Expected churners (Σ p) | **1,721** |
| Average annual margin | €562 |
| Average CLV (risk-adjusted) | **€829** |
| Total CLV | **€8.29M** |
| Average potential CLV | €1,384 |
| Expected value loss from churn | **€2.02M** |

Note: 9.6% of customers have `annual_margin = 0`; only 0.6% have a zero balance.

Comparison of the two campaign options:

| Campaign KPI | Contact every tier (P1–P4) | **High-priority only** |
|---|---|---|
| Customers contacted | 10,000 | **1,566** |
| Predicted churn of the contacted group | 17.2% | **41.0%** |
| Total retention cost | €97.9k | €84.7k |
| Retention cost / customer | €9.8 | €54.1 |
| Customers expected to be saved | 167.2 | 136.7 |
| Cost / customer saved | €586 | €619 |
| Expected CLV saved | €275k | €236k |
| ROI | 1.81× | **1.78×** |

ROI by priority level:

| Priority level | Customers | Predicted churn | Avg potential CLV | Expected value loss | Cost | Value saved | ROI |
|---|---|---|---|---|---|---|---|
| P1 – Save now | 172 | 47.9% | €3,107 | €254k | €27.9k | €76.2k | 1.74× |
| P2 – Save efficiently | 1,399 | 40.2% | €1,874 | €798k | €56.9k | €159.5k | 1.80× |
| P3 – Nurture | 3,574 | 16.8% | €2,308 | €778k | €10.7k | €38.9k | 2.63× |
| P4 – Low touch | 4,855 | 9.8% | €501 | €194k | €2.4k | €0 | - |

**Observations:**

- P1 and P2 hold 16% of customers and account for **52% of the expected value loss** and 87% of the budget.
- **ROI is much lower than in the final version** (1.8× vs 4.1×). CLV here is about 3 times lower, because the average balance is only €34k vs €76k, while contact costs stay the same.
- P1 has only 172 customers: very few customers are both high-risk and high-value. P3 holds €778k of expected value loss, almost as much as P2, mostly from high-value customers at medium risk. A low-cost nurture journey for P3 therefore matters more than in the final version.

---

## 2. Segments and personas

### 2.1 Personas


| Cluster | Model team label (`segment_label`) | Persona |
|---|---|---|
| 1 | High app engagement / Frequent transaction | **Engaged Digital Users** |
| 0 | Low app engagement / Low transaction | **Disengaged Low-activity Users** |

### 2.2 Segment profiles

| Metric | Engaged Digital Users | Disengaged Low-activity Users |
|---|---|---|
| Customers | 5,569 (56%) | 4,431 (44%) |
| App logins / month | **24.9** | **9.2** |
| Transactions / month | **17.6** | **8.3** |
| Transaction value / month | €1,958 | €821 |
| Recency (days) | 3.8 | 7.5 |
| Mobile transaction share | 69% | 60% |
| 12-month transaction trend | +0.004 | **−0.022** |
| Complaints / unresolved (12 months) | 0.62 / 0.11 | 0.63 / 0.14 |
| `active_member` | **89%** | **16%** |
| Age / tenure | 38.5 / 4.9 | 40.5 / 4.3 |
| Salary / balance | €45.0k / €36.4k | €39.0k / €30.2k |
| Products / has credit card | **2.02** / 51% | **1.63** / 43% |

Unlike the final version, here the Engaged group is also **wealthier and more deeply engaged**: salary, balance and number of products are all higher. The Disengaged group has a declining transaction trend.

### 2.3 Churn × CLV by segment

| Persona | Predicted churn | % high-risk customers | Margin/year | Avg CLV | % of total CLV | Expected value loss | % of value loss | High-priority customers | Budget |
|---|---|---|---|---|---|---|---|---|---|
| Disengaged Low-activity Users | **24.8%** | **24.5%** | €484 | €445 | 23.8% | €1.20M | **59.3%** | **1,187** | €70.0k |
| Engaged Digital Users | 11.2% | 3.6% | €624 | **€1,134** | **76.2%** | €0.82M | 40.7% | 379 | €27.9k |

The Engaged group's average CLV is 2.5 times higher, for two reasons:

- higher margin (€624 vs €484);
- much lower quarterly churn. With `r = (1 − p)^4`, a quarterly churn of 24.8% means only about 32% of customers are retained after one year.

### 2.4 Further split by balance

Only 0.6% of customers have a zero balance, so this version splits by three balance levels:

| Group | Customers | Avg balance | Predicted churn | % of total CLV | % of expected value loss | High-priority customers |
|---|---|---|---|---|---|---|
| **Disengaged, balance €20–60k** | 1,444 | €36.7k | **28.7%** | 7.1% | **27.4%** | 535 |
| **Disengaged, balance ≥ €60k** | 717 | €100.2k | 20.1% | 14.9% | **25.9%** | 373 |
| Disengaged, balance < €20k | 2,270 | €4.0k | 23.7% | 1.8% | 6.1% | 279 |
| Engaged, balance ≥ €60k | 1,146 | €107.7k | 8.5% | **48.0%** | 19.6% | 172 |
| Engaged, balance €20–60k | 1,785 | €37.7k | 12.6% | 21.7% | 16.3% | 132 |
| Engaged, balance < €20k | 2,638 | €4.4k | 11.4% | 6.5% | 4.8% | 75 |

- **Disengaged customers with a balance of €20k or more** (2,161 customers, 22% of the portfolio) carry **53% of the expected value loss**. They are the main campaign target.
- *Engaged, balance ≥ €60k* holds almost half of total CLV at low risk (8.5%). This group should be protected through relationship care, not costly retention incentives.
- Customers with a balance under €20k (49% of the portfolio) carry only 11% of the expected value loss. Low-cost automated channels should be used for them.

### 2.5 Churn factors

The table below gives the average predicted churn probability for each factor, split by segment, and the share of customers classed as high priority.

| Factor | Overall predicted churn | Disengaged | Engaged | High-priority share |
|---|---|---|---|---|
| 0 complaints | 13.9% | 20.2% | 8.8% | 11.1% |
| 1 complaint | 17.8% | 26.3% | 11.4% | 16.7% |
| 2 complaints | 24.9% | 33.7% | 17.9% | 26.6% |
| **3+ complaints** | **41.6%** | **55.7%** | 28.8% | 46.8% |
| Transactions rising / stable | 11.7% | 16.2% | 9.3% | 7.7% |
| **Transactions declining** | **22.9%** | **30.4%** | 13.9% | 23.9% |
| **1 product** | **24.1%** | **31.1%** | 16.2% | 21.5% |
| 2 products | 14.5% | 19.6% | 10.8% | 16.0% |
| 3 products | 7.5% | 10.5% | 6.0% | 4.7% |
| 4 products | 4.3% | 7.6% | 3.1% | 1.7% |
| France / Germany / Spain | 16.4% / 17.7% / 18.2% | 23.7% / 26.9% / 24.9% | 10.6% / 11.5% / 12.1% | 14.3% / 20.0% / 13.9% |
| Age ≤ 30 / 41–50 / > 60 | 15.6% / 18.0% / 20.8% | 23.1% / 25.9% / 24.3% | 10.6% / 11.4% / 13.4% | 11.3% / 18.1% / 17.6% |
| Female / Male | 17.3% / 17.2% | 24.7% / 24.8% | 11.3% / 11.1% | 15.9% / 15.5% |
| With / without credit card | 15.5% / 18.8% | 22.8% / 26.2% | 10.6% / 11.9% | 14.7% / 16.5% |

- **Complaints, transaction trend and number of products are the main risk factors.** They compound with the segment: Disengaged customers with 3+ complaints have a predicted churn of **55.7%** within one quarter.
- **Demographics make almost no difference**: the gaps by country, age and gender are only about 5 percentage points or less. This is the opposite of the final version, where Germany and age 41–60 are the strongest factors.
- Within each segment, `active_member` adds almost no further difference (Disengaged: 25.0% vs 23.5%), because the behavioural segments already reflect the activity level.
- Profile of the 1,566 high-priority customers: 71% are not active, 68% hold only 1 product, and 60% have at least one complaint. The group's average balance is €53k, vs €34k for the whole portfolio. By country: France 46%, Germany 33%, Spain 22%.

---

## 3. High-priority customers

### 3.1 Risk × Value matrix

- **Risk (churn probability within the quarter):** High when p ≥ 0.35; Medium when 0.15 ≤ p < 0.35; Low when p < 0.15.
- **Value:** based on `clv_potential`. High when ≥ P75 (€1,964); Low when < P25 (€189); Medium otherwise.

| Risk \ Value | High | Medium | Low |
|---|---|---|---|
| **High** | **172 → P1** | 847 → P2 | 267 → P3 |
| **Medium** | 552 → P2 | 1,531 → P3 | 734 → P4 |
| **Low** | 1,776 → P3 | 2,622 → P4 | 1,499 → P4 |

**High-priority customers** = P1/P2 with `expected_net_benefit > 0`. **1,566 customers** meet this condition (172 P1 and 1,394 P2; 5 P2 customers are excluded because their cost exceeds the benefit). The group's average predicted churn probability is **41.0%**.

| Persona | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| Disengaged Low-activity Users | 153 | 1,039 | 1,469 | 1,770 |
| Engaged Digital Users | 19 | 360 | 2,105 | 3,085 |

### 3.2 Top 10 priority customers

| Rank | Customer ID | Persona | Country | Age | Products | Active | Balance | p churn (quarter) | Potential CLV | Retention cost | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | CUST-105261 | Disengaged | Germany | 39 | 1 | 0 | €181.5k | 0.66 | €6,701 | €240 | €1,080 |
| 2 | CUST-101424 | Disengaged | France | 46 | 1 | 0 | €176.9k | 0.61 | €6,572 | €240 | €960 |
| 3 | CUST-107688 | Disengaged | Germany | 47 | 1 | 0 | €211.8k | 0.46 | €7,878 | €240 | €852 |
| 4 | CUST-108332 | Disengaged | Germany | 48 | 2 | 1 | €121.3k | 0.67 | €4,710 | €231 | €718 |
| 5 | CUST-106796 | Disengaged | Germany | 46 | 1 | 0 | €146.8k | 0.59 | €5,345 | €240 | €710 |
| 6 | CUST-104356 | Disengaged | Germany | 27 | 1 | 0 | €108.8k | 0.73 | €4,081 | €206 | €688 |
| 7 | CUST-104137 | Disengaged | Germany | 49 | 1 | 0 | €184.9k | 0.45 | €6,741 | €240 | €680 |
| 8 | CUST-104804 | Disengaged | France | 22 | 1 | 0 | €94.5k | 0.80 | €3,478 | €181 | €654 |
| 9 | CUST-102913 | Disengaged | Germany | 38 | 1 | 0 | €95.3k | 0.78 | €3,505 | €182 | €638 |
| 10 | CUST-109717 | Disengaged | France | 45 | 1 | 0 | €113.2k | 0.67 | €4,196 | €210 | €638 |

All 10 customers are Disengaged with balances above €94k, and 9 of 10 hold only 1 product. This is exactly the profile of "wealthy but thinly engaged customers who are going inactive".

The full list is in `customer_intelligence/outputs/synthetic/high_priority_customers.csv`.

---

## 4. Retention strategy recommendations

### 4.1 By segment

- **Disengaged Low-activity Users:** reactivation journey, resolving outstanding complaints, time-limited cashback; phone calls for P1 customers.
- **Engaged Digital Users:** retention through the relationship and products (savings, salary transfer, premium tier upgrade).

### 4.2 By action group

1. **Disengaged with a balance ≥ €20k** (2,161 customers, 53% of the expected value loss, 908 high-priority customers). **Top priority.**
   - RM calls for P1 customers.
   - Reactivation journey for P2.
   - Measure by reactivation rate and balance retained.
2. **Treat complaints as an early-warning signal.** Predicted churn rises from 13.9% (0 complaints) to 41.6% (3+ complaints). The bank should:
   - trigger a service recovery process from the second complaint;
   - prioritise closing unresolved tickets for P1/P2 customers.
3. **Monitor declining transactions.** Customers with declining transactions have double the predicted churn (22.9% vs 11.7%). This signal can trigger a re-engagement journey before the customer stops completely.
4. **Cross-sell a second product.** Churn falls steadily with the number of products (24.1% → 14.5% → 7.5% → 4.3%). In this dataset, cross-selling is a clear retention lever. This is **the opposite of the final version**, where 3–4 products go with very high churn.
5. **Engaged with a balance ≥ €60k** (48% of total CLV, 8.5% risk): relationship care and periodic interest rate reviews, placed in P3 (nurture). No costly incentives are needed.
6. **Customers with a balance under €20k:** use only low-cost automated channels.

### 4.3 Rollout priorities

1. **172 P1 customers**: about €28k in cost, expected value saved about €76k.
2. **1,394 P2 customers** via digital channels: about €57k in cost, expected value saved about €160k.
3. **P3** (3,574 customers, €778k of expected value loss): automated nurture journey, ROI 2.6×.
4. Set up a **control (hold-out) group** to measure the actual save rate. With an ROI of only about 1.8×, the campaign breaks even when the actual save rate is only about 36% of the assumed rate. This safety margin is much thinner than in the final version.

---

## 5. Outputs

| File | Contents |
|---|---|
| `data/processed/customer_intelligence.csv` | Customer Intelligence dataset, processed version (10,000 rows): profile, behaviour, segment, persona, churn probability, CLV, priority level, cost and recommended action |
| `customer_intelligence/outputs/synthetic/kpi_summary.csv` | Portfolio and campaign KPIs |
| `customer_intelligence/outputs/synthetic/segment_profiles.csv` | Profiles of the 2 segments |
| `customer_intelligence/outputs/synthetic/segment_recommendations.csv` | Strategy by persona |
| `customer_intelligence/outputs/synthetic/high_priority_customers.csv` | 1,566 high-priority customers, ranked |
| `customer_intelligence/outputs/synthetic/priority_summary.csv` | Summary and ROI by P1–P4 |

---

## 6. Limitations

1. **The clustering configuration was selected on the merged data** and reapplied to the processed data. The optimal k for the processed data may differ.
2. **Two model features are derived** (`avg_monthly_amount_2025`, `avg_monthly_complaints`) using the merged file's formulas. `avg_monthly_tx_2025` is defined slightly differently in the two files (section 1).
3. **All churn rates are predictions.** The pipeline does not use the `churn` label, so it does not validate accuracy itself. The Model team has only evaluated the model on the merged data; accuracy on the processed data has not been formally evaluated.
4. **Probabilities are trained without class weights** so that they are on the right scale for CLV (see section 1.1 of [report.md](report.md)).
5. **CLV is extrapolated from one quarter's risk** (`r = (1 − p)^4`, constant hazard). For high-risk customers, risk-adjusted CLV is very sensitive to this assumption; `clv_potential` and the priority ranking are not affected.
6. **All data is generated,** and the business assumptions have not been calibrated. They should be validated with an A/B test.
