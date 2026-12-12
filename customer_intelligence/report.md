# Customer Intelligence Report — Final (Merged) Dataset

Re-run: `python -m src.customer_intelligence.pipeline` (this dataset is the default).

---

## 0. Executive summary

- **The predicted churn rate is 20.3%**, i.e. about **2,027 customers** out of 10,000 are expected to leave. Probabilities come from the **Model team's XGBoost** (the best model, ROC-AUC 0.873 according to `models/results.json`).
- **Total CLV (risk-adjusted, 5 years) ≈ €26.7M**, an average of €2,674 per customer. **Expected value loss from churn ≈ €7.02M.**
- **Two behavioural segments**:
  - *Engaged Digital Users* (55% of customers): predicted churn 15.7%, holding **61% of total CLV**.
  - *Disengaged Low-activity Users* (45% of customers): predicted churn **25.8%**, carrying **57% of the expected value loss**.
- **Value and risk are concentrated in customers with a balance.** 36% of customers have a zero balance but account for only 0.7% of the expected value loss. The *Disengaged with a balance* group alone (2,902 customers, average balance €120k) accounts for **56% of the expected value loss**.
- **2,099 high-priority customers** (21% of the portfolio) have an average predicted churn probability of **52.4%**, 2.6 times the average. A campaign targeting only this group:
  - costs about **€232k**;
  - is expected to retain about **255 customers**, worth **€1.19M in CLV**;
  - **ROI ≈ 4.1×** (under the assumptions in section 2.4).
- **Behavioural segments alone do not explain churn.** The strongest factors are still **country (Germany: 32%), age 41–60 (34–54%) and number of products**. Of the 2,099 high-priority customers, 54% are in Germany and 68% are aged 41–60. The strategy therefore needs to combine segments with these factors (section 5).

---


## 1. Business KPI definitions

### 1.1 Churn rate

- **Predicted churn rate** = the mean of the model's `churn_probability`.
- **Expected churners** = the sum of `churn_probability`, i.e. the number of customers expected to leave.
- The report does not use the observed churn rate from the dataset's label.

### 1.2 CLV

```
annual_margin = 1.5% × balance + 0.25% × tx_amount_12m
              + €40 × (products_number − 1) + €30 × credit_card
              − €25 − €15 × complaints_12m                    (floored at 0)
annual_retention r = 1 − p
CLV           = Σ_{t=1..5} annual_margin × r^t / 1.1^t
clv_potential = CLV with r = 85%   (the value the bank loses if the customer leaves)
expected_value_loss = p × clv_potential
```

### 1.3 Retention cost and ROI

| Priority level | Action | Contact cost | Incentive | Assumed save rate |
|---|---|---|---|---|
| P1 – Save now | RM call within 7 days + personal offer | €40 | 10% of margin, €20–200 | 30% |
| P2 – Save efficiently | Targeted digital offer | €8 | 5% of margin, €10–60 | 20% |
| P3 – Nurture | Loyalty / engagement journey | €3 | — | 5% |
| P4 – Low touch | Standard communication | €0.5 | — | 0% |

`expected_value_saved = p × save_rate × clv_potential`, `expected_net_benefit = expected_value_saved − retention_cost`, `ROI = (Σ value saved − Σ cost) / Σ cost`.

### 1.4 Assumptions

Interest margin 1.5%, transaction fee 0.25%, €40 per additional product, €30 per card, €25 cost to serve, €15 per complaint, 5-year horizon, 10% discount rate, "healthy" retention 85%, save rates 30/20/5/0%. All of these are **team assumptions** (`src/customer_intelligence/config.py`). The absolute CLV and ROI figures depend heavily on them; **the ranking between groups and between customers is much more stable**.

---

## 2. Portfolio KPIs

| KPI | Value |
|---|---|
| Customers | 10,000 |
| Predicted churn rate (mean p) | **20.3%** |
| Expected churners (Σ p) | **2,027** |
| Average annual margin | €1,192 |
| Average CLV (risk-adjusted) | **€2,674** |
| Total CLV | **€26.7M** |
| Average potential CLV | €2,935 |
| Expected value loss from churn | **€7.02M** |

Note: 36.2% of customers have a zero balance; 3.3% have `annual_margin = 0`.

Comparison of the two campaign options:

| Campaign KPI | Contact every tier (P1–P4) | **High-priority only** |
|---|---|---|
| Customers contacted | 10,000 | **2,099** |
| Predicted churn of the contacted group | 20.3% | **52.4%** |
| Total retention cost | €242.6k | €231.8k |
| Retention cost / customer | €24.3 | €110.4 |
| Customers expected to be saved | 283.7 | 255.2 |
| Cost / customer saved | €855 | €908 |
| Expected CLV saved | €1.26M | €1.19M |
| ROI | 4.19× | **4.12×** |

ROI by priority level:

| Priority level | Customers | Predicted churn | Avg potential CLV | Expected value loss | Cost | Value saved | ROI |
|---|---|---|---|---|---|---|---|
| P1 – Save now | 548 | 64.5% | €5,641 | €1.99M | €131.4k | €598.0k | 3.55× |
| P2 – Save efficiently | 1,555 | 48.1% | €4,393 | €2.94M | €100.5k | €588.6k | 4.86× |
| P3 – Nurture | 2,709 | 20.8% | €4,109 | €1.45M | €8.1k | €72.4k | 7.91× |
| P4 – Low touch | 5,188 | 7.0% | €1,600 | €0.63M | €2.6k | €0 | — |

**Observations:**

- P1 and P2 hold only 21% of customers but account for **70% of the expected value loss** and 96% of the budget.
- Targeting only the high-priority group retains about 94% of the value saved by contacting the whole portfolio.
- P3 has the highest ROI (7.9×) because its cost is very low (€3/customer), but its absolute value is small (€72k). It is an automated journey that should run in parallel, not the main campaign.

---

## 3. Segments and personas

### 3.1 Persona naming

Two clusters are built **on behaviour only**. Personas are assigned from the cluster means (`segment_analysis._persona_merged`), based on monthly app logins and monthly transactions compared with the overall average:

| Cluster | Model team label (`segment_label`) | Persona |
|---|---|---|
| 0 | High app engagement / Frequent transaction | **Engaged Digital Users** |
| 1 | Low app engagement / Low transaction | **Disengaged Low-activity Users** |


### 3.2 Segment profiles

| Metric | Engaged Digital Users | Disengaged Low-activity Users |
|---|---|---|
| Customers | 5,464 (55%) | 4,536 (45%) |
| App logins / month | **23.7** | **9.3** |
| Transactions / month | **16.8** | **7.8** |
| Transaction value / month | €1,795 | €786 |
| Recency (days) | 1.1 | 5.8 |
| Mobile transaction share | 69% | 60% |
| Complaints / 12 months | 0.99 | 0.75 |
| `active_member` (Kaggle) | **81%** | **16%** |
| Age / tenure | 38.4 / 5.1 | 39.6 / 5.0 |
| Balance / salary | €76.1k / €102.1k | €76.9k / €97.7k |
| Products / has credit card | 1.56 / 72% | 1.49 / 69% |

The two clusters are almost identical in balance, salary, age and tenure. They differ only in activity level. The behavioural clusters largely match Kaggle's original `active_member` field (81% vs 16%), because the behavioural data was generated from the customers' existing attributes.

### 3.3 Churn × CLV by segment

| Persona | Predicted churn | % high-risk customers | Margin/year | Avg CLV | % of total CLV | Expected value loss | % of value loss | High-priority customers | Budget |
|---|---|---|---|---|---|---|---|---|---|
| Disengaged Low-activity Users | **25.8%** | **26.5%** | €1,182 | €2,309 | 39.2% | €3.98M | **56.7%** | 1,225 | €144.1k |
| Engaged Digital Users | 15.7% | 12.0% | €1,199 | **€2,978** | **60.8%** | €3.04M | 43.3% | 874 | €98.5k |

The two groups have almost the same margin (about €1,190/year). The difference in CLV comes entirely from churn risk.

### 3.4 Further split by balance

With only 2 clusters, each cluster is still very heterogeneous. The variable that separates value most clearly is whether the customer has a balance:

| Group | Customers | Avg balance | Predicted churn | % of total CLV | % of expected value loss | High-priority customers |
|---|---|---|---|---|---|---|
| **Disengaged + has balance** | 2,902 | €120.3k | **30.1%** | 38.4% | **56.4%** | **1,194** |
| Engaged + has balance | 3,481 | €119.5k | 18.7% | **59.2%** | 42.9% | 827 |
| Disengaged + zero balance | 1,634 | €0 | 18.3% | 0.7% | 0.3% | 31 |
| Engaged + zero balance | 1,983 | €0 | 10.3% | 1.6% | 0.4% | 47 |

- **99% of the expected value loss sits in the two groups with a balance.** The two zero-balance groups (36% of customers) have almost no value to protect.
- In both clusters, the model predicts **higher** churn for customers with a balance than for zero-balance customers (30.1% vs 18.3%; 18.7% vs 10.3%). This is a relationship the model learned from the Kaggle dataset.

### 3.5 Churn factors outside the clustering features

The table below gives the average predicted churn probability for each factor, split by segment, and the share of customers classed as high priority.

| Factor | Overall predicted churn | Disengaged | Engaged | High-priority share |
|---|---|---|---|---|
| Germany | **32.0%** | **40.4%** | 25.8% | 45.4% |
| France | 16.2% | 21.3% | 11.8% | 12.8% |
| Spain | 16.8% | 21.5% | 12.5% | 12.9% |
| Age ≤ 30 | 7.9% | 10.2% | 6.6% | 4.9% |
| Age 31–40 | 12.1% | 14.3% | 10.2% | 10.0% |
| Age 41–50 | **33.7%** | 38.7% | 28.6% | 41.8% |
| Age 51–60 | **54.0%** | **69.7%** | 39.1% | 57.1% |
| Age > 60 | 26.3% | 40.0% | 15.7% | 28.4% |
| Female / Male | 24.4% / 16.9% | 30.4% / 21.8% | 19.1% / 12.9% | 26.2% / 16.7% |
| 1 product | 27.3% | 34.3% | 20.6% | 30.1% |
| 2 products | **8.0%** | 10.2% | 6.4% | 6.2% |
| 3 / 4 products | **81.6% / 93.1%** | 85.2% / 95.2% | 78.7% / 91.5% | 85.3% / 98.3% |

- **Behavioural segments and demographic factors compound risk.** In every age group, country and gender, Disengaged customers have higher predicted churn than Engaged customers. The highest is Disengaged customers aged 51–60, at 69.7%.
- Of the 2,099 high-priority customers, **54.3% are in Germany** and **67.8% are aged 41–60**.
- **Holding 2 products is the safest level** (8.0%), compared with 27.3% for a single product. The 82–93% predicted churn for customers with 3–4 products reflects a known anomaly of the Kaggle dataset that the model learned. It should not be read as "selling more products increases churn".
- **Note on transaction trend:** the model predicts **lower** churn for customers with `tx_trend_slope_12m < 0` (declining transactions) than for customers with a rising trend (24.0% vs 28.7% in the Disengaged group). This is counter-intuitive and most likely caused by how the behavioural data was generated. The transaction trend should not be used as an early-warning signal until real data is available.

---

## 4. High-priority customers

### 4.1 Risk × Value matrix

- **Risk:** High when p ≥ 0.35; Medium when 0.15 ≤ p < 0.35; Low when p < 0.15.
- **Value:** based on `clv_potential`. High when ≥ P75 (€4,817); Low when < P25 (€176); Medium otherwise.

| Risk \ Value | High | Medium | Low |
|---|---|---|---|
| **High** | **548 → P1** | 932 → P2 | 374 → P3 |
| **Medium** | 623 → P2 | 1,006 → P3 | 367 → P4 |
| **Low** | 1,329 → P3 | 3,062 → P4 | 1,759 → P4 |

**High-priority customers** = P1/P2 with `expected_net_benefit > 0`. **2,099 customers** meet this condition (548 P1 and 1,551 P2; 4 P2 customers are excluded because their cost exceeds the benefit). The group's average predicted churn probability is **52.4%**.

Distribution by segment:

| Persona | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| Disengaged Low-activity Users | 340 | 885 | 1,220 | 2,091 |
| Engaged Digital Users | 208 | 670 | 1,489 | 3,097 |

### 4.2 Top 10 priority customers

| Rank | Customer ID | Persona | Country | Age | Products | Balance | p churn | Potential CLV | Retention cost | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 15757408 | Engaged Digital Users | Spain | 38 | 3 | €250.9k | 0.98 | €9,594 | €240 | €2,571 |
| 2 | 15599329 | Engaged Digital Users | France | 49 | 4 | €195.2k | 0.99 | €7,725 | €240 | €2,062 |
| 3 | 15715622 | Engaged Digital Users | France | 57 | 1 | €238.4k | 0.80 | €8,837 | €240 | €1,886 |
| 4 | 15654562 | Disengaged Low-activity Users | Spain | 45 | 4 | €174.1k | 0.98 | €6,804 | €240 | €1,760 |
| 5 | 15609824 | Disengaged Low-activity Users | France | 41 | 3 | €176.8k | 0.97 | €6,853 | €240 | €1,759 |
| 6 | 15623314 | Disengaged Low-activity Users | Germany | 59 | 1 | €190.4k | 0.94 | €7,095 | €240 | €1,755 |
| 7 | 15704442 | Engaged Digital Users | France | 53 | 4 | €169.4k | 0.99 | €6,599 | €240 | €1,721 |
| 8 | 15653776 | Disengaged Low-activity Users | Germany | 57 | 4 | €162.1k | 0.99 | €6,219 | €240 | €1,615 |
| 9 | 15620268 | Engaged Digital Users | Germany | 43 | 1 | €212.7k | 0.78 | €7,859 | €240 | €1,611 |
| 10 | 15815271 | Disengaged Low-activity Users | Germany | 43 | 3 | €165.0k | 0.96 | €6,272 | €240 | €1,575 |

All of the top 10 have balances above €160k, and most are aged 41–59 or hold 3–4 products. Half of them are *Engaged*: a high activity level does not mean a customer is safe when the other factors (age, number of products) are unfavourable. The ranking is per customer, not per cluster.

The full list is in `customer_intelligence/outputs/merged/high_priority_customers.csv`.

---

## 5. Retention strategy recommendations

### 5.1 By segment

| Persona | Goal | Strategy | Suggested incentive | Channel |
|---|---|---|---|---|
| **Disengaged Low-activity Users** | Reactivate customers whose app use and transactions have dropped | Re-engagement journey triggered when logins/transactions fall; resolve outstanding complaints; exit-reason survey | Time-limited cashback on the next card spend, fee waivers, reactivation bonus | Email + SMS + push; phone calls for high-CLV P1 customers |
| **Engaged Digital Users** | Keep active app users and convert engagement into deposits and products | Savings goals, salary-transfer offers, a second product; life-stage offers for customers aged 41–60 | Savings interest bonus, salary-transfer bonus, premium tier trial for high-balance customers | Personalised in-app offers; RM calls for high-CLV P1 customers |

### 5.2 By action group (combining segment, balance and risk factors)

Because there are only 2 segments, the portfolio should be split into the following action groups:

1. **Disengaged + has balance** (2,902 customers, 56% of the expected value loss, 1,194 high-priority customers). **Top priority.**
   - Use RMs for P1 customers (340 Disengaged customers).
   - Run a reactivation journey for P2.
   - Measure by reactivation rate and balance retained.
2. **Engaged + has balance** (3,481 customers, 43% of the expected value loss). These customers are still active, so the risk comes from demographics and products:
   - Review interest rates for high-balance customers.
   - Retirement, investment and insurance bundles for customers aged 41–60.
   - The app is the main channel, plus RMs for P1.
3. **Zero-balance customers** (3,617 customers, under 1% of the expected value loss). **Use only low-cost automated channels.** The goal is to turn them into depositors (round-up savings, salary-transfer offers), not to spend on retention.

Additional strategies for factors outside the segments:

- **Germany:** predicted churn is double that of France and Spain (40% in the Disengaged group), and Germany makes up 54% of the high-priority list. Investigate the specific causes (pricing, competition, service) and set a separate retention budget for this market.
- **Single-product customers:** predicted churn 27.3%, vs 8.0% with 2 products. Cross-selling a second product (credit card, savings account) is the clearest retention lever.
- **Customers with 3–4 products:** predicted churn 82–93%. Review their experience (overlapping fees, unsuitable cross-selling). **Do not push further cross-selling** to this group.

### 6.3 Rollout priorities

1. Start with the **548 P1 customers**: about €131k in cost, targeting €1.99M of expected value loss, with an expected value saved of about €598k.
2. Then run a digital campaign for the **1,551 P2 customers**: about €100k in cost, expected value saved about €589k, ROI 4.9×.
3. Put P3 into an automated journey; keep P4 on standard communication.
4. Set up a **control (hold-out) group** in each priority level to measure the actual save rate. This is the assumption with the largest impact on ROI.

---

## 8. Outputs

| File | Contents |
|---|---|
| `data/processed/customer_intelligence_merged.csv` | Customer Intelligence dataset (10,000 rows): profile, behaviour, segment, persona, churn probability, CLV, priority level, cost and recommended action for each customer |
| `customer_intelligence/outputs/merged/kpi_summary.csv` | Portfolio and campaign KPIs |
| `customer_intelligence/outputs/merged/segment_profiles.csv` | Profiles of the 2 segments |
| `customer_intelligence/outputs/merged/segment_recommendations.csv` | Strategy by persona |
| `customer_intelligence/outputs/merged/high_priority_customers.csv` | 2,099 high-priority customers, ranked |
| `customer_intelligence/outputs/merged/priority_summary.csv` | Summary and ROI by P1–P4 |

Files in `customer_intelligence/outputs/` are excluded by `.gitignore` (`*.csv`). Re-run the pipeline to create them; only the dataset in `data/processed/` is committed to git.

---

## 9. Limitations

1. **The Model team does not yet export per-customer results.** The pipeline imports and re-runs the Model team's code (takes about 1 minute). If the Model team changes the clustering configuration, re-run `models/clustering/main.py` to update `results.json`, then re-run this pipeline. If they change the classification model or feature set, `models_bridge.predict_churn` needs updating.
2. **The churn probabilities differ from the model in the Model report in one respect:** the pipeline trains without class weights so that the probabilities are correctly calibrated (section 1.1). The customer ranking is not affected.
3. **All churn rates are predictions.** The pipeline does not use the `churn` label, so it does not validate accuracy itself. Model accuracy is evaluated by the Model team (`models/results.json`). After the campaign, the actual churn of each priority level should be measured to validate the results.
4. **The segmentation has only 2 clusters,** with a silhouette of 0.21. The two clusters overlap and mainly reflect `active_member`. The report compensates by splitting by balance and demographic factors, but those groups are not outputs of the clustering model.
5. **The behavioural data is generated.** Some relationships are unrealistic, for example customers with declining transactions have lower predicted churn (section 4.5).
6. **The Kaggle churn label (which the model learns) has no time frame.** The report treats the predicted probability as churn within 1 year. Under a different interpretation, the risk-adjusted CLV would change; `clv_potential` and the priority ranking would not.
7. **The business assumptions** (margin, costs, save rates) have not been calibrated with real data. They should be validated with an A/B test.
