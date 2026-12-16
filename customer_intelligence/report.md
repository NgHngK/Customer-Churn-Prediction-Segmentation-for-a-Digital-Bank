# Customer Intelligence Report — Final Dataset

Input: `data/final/final_features.csv` (10,000 Kaggle customers + regenerated 2025 behaviour, 61 columns).
Re-run: `python -m src.customer_intelligence.pipeline`.

---

## 0. Executive summary

- **The predicted churn rate is 20.2%**, i.e. about **2,020 customers** out of 10,000 are expected to leave. Probabilities come from the **Model team's best classifier**, XGBoost on 38 features (test ROC-AUC 0.888 in `models/classification/results_classification.json`).
- **Total CLV (risk-adjusted, 5 years) ≈ €28.2M**, an average of €2,824 per customer. **Expected value loss from churn ≈ €7.06M.**
- **Two segments of very different size**:
  - *Dormant Customers* (538 customers, 5%): stopped transacting on average 168 days ago. Predicted churn **43.1%**. They hold 3% of total CLV but **11% of the expected value loss**.
  - *Mainstream Active Customers* (9,462 customers, 95%): predicted churn 18.9%, but they carry **89% of the expected value loss** because of their number.
- **The segment finds dormant customers; it does not rank everyone else.** Within the mainstream group, risk depends on age, country, number of products, complaints and falling transactions (section 3.5).
- **Value at risk is almost entirely in customers with a balance.** 36% of customers have a zero balance and account for under 1% of the expected value loss.
- **2,065 high-priority customers** (21% of the portfolio) have an average predicted churn of **56.4%**, 2.8 times the average. A campaign targeting only this group:
  - costs about **€230k**;
  - is expected to retain about **270 customers**, worth **€1.25M in CLV**;
  - **ROI ≈ 4.4×** (under the assumptions in section 1.4).
- **Complaints and falling transactions are now usable warning signs.** Predicted churn rises from 15.0% with no complaint to 40.1% with 3 or more, and from 14.9% to 24.3% when transactions are declining.

### What changed from the previous run

| | Previous data | New data |
|---|---|---|
| Input | `final_data/customer_master_merged.csv` (46 columns) | `final/final_features.csv` (61 columns) |
| Clustering | K-Means, k = 2, 7 behaviour features | K-Means, k = 2, 20 behaviour + profile features |
| Silhouette (each on its own feature space) | 0.21 | 0.41 |
| Segments | Engaged 55% / Disengaged 45% | Mainstream Active 95% / Dormant 5% |
| Classifier test ROC-AUC | 0.873 | 0.888 |
| Predicted churn rate | 20.3% | 20.2% |
| Total CLV | €26.7M | €28.2M |
| Expected value loss | €7.02M | €7.06M |
| High-priority customers (avg predicted churn) | 2,099 (52.4%) | 2,065 (56.4%) |
| Campaign cost / value saved / ROI | €232k / €1.19M / 4.12× | €230k / €1.25M / 4.45× |

The Kaggle profiles and labels are the same; only the generated behaviour and the models changed. Portfolio totals are therefore stable, but the list of people is not: **1,637 of the 2,065 high-priority customers (79%) were also on the previous list**. The business assumptions are unchanged.

---

## 1. Business KPI definitions

### 1.1 Churn rate

- **Predicted churn rate** = the mean of the model's `churn_probability`.
- **Expected churners** = the sum of `churn_probability`, i.e. the number of customers expected to leave.
- Each customer is scored **out-of-fold** (5-fold): by a model that never saw their own label. The model is trained without class weights so the probabilities stay calibrated, because CLV and expected loss use them directly.
- Segments, CLV and priorities do not use the dataset's `churn` label. As a separate check, the out-of-fold scores reach ROC-AUC 0.891, and the mean score (20.2%) is close to the observed churn rate (20.4%).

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

Interest margin 1.5%, transaction fee 0.25%, €40 per additional product, €30 per card, €25 cost to serve, €15 per complaint, 5-year horizon, 10% discount rate, "healthy" retention 85%, save rates 30/20/5/0%. All of these are **team assumptions** (`src/customer_intelligence/config.py`). The absolute CLV and ROI figures depend heavily on them; **the customer list is much more stable**: changing one assumption at a time moves ROI between 1.7× and 9.9×, while at least 94% of the high-priority customers stay on the list (`python -m src.customer_intelligence.robustness`).

---

## 2. Portfolio KPIs

| KPI | Value |
|---|---|
| Customers | 10,000 |
| Predicted churn rate (mean p) | **20.2%** |
| Expected churners (Σ p) | **2,020** |
| Average annual margin | €1,216 |
| Average CLV (risk-adjusted) | **€2,824** |
| Total CLV | **€28.2M** |
| Average potential CLV | €2,995 |
| Expected value loss from churn | **€7.06M** |

Note: 36.2% of customers have a zero balance; 2.3% have `annual_margin = 0`.

Comparison of the two campaign options:

| Campaign KPI | Contact every tier (P1–P4) | **High-priority only** |
|---|---|---|
| Customers contacted | 10,000 | **2,065** |
| Predicted churn of the contacted group | 20.2% | **56.4%** |
| Total retention cost | €240.5k | €229.9k |
| Retention cost / customer | €24.0 | €111.3 |
| Customers expected to be saved | 296.8 | 270.2 |
| Cost / customer saved | €810 | €851 |
| Expected CLV saved | €1.32M | €1.25M |
| ROI | 4.47× | **4.45×** |

ROI by priority level:

| Priority level | Customers | Predicted churn | Avg potential CLV | Expected value loss | Cost | Value saved | ROI |
|---|---|---|---|---|---|---|---|
| P1 – Save now | 555 | 67.1% | €5,672 | €2.11M | €133.2k | €633.3k | 3.76× |
| P2 – Save efficiently | 1,511 | 52.5% | €4,271 | €3.09M | €96.7k | €618.5k | 5.39× |
| P3 – Nurture | 2,650 | 20.0% | €4,259 | €1.27M | €8.0k | €63.3k | 6.96× |
| P4 – Low touch | 5,284 | 6.1% | €1,715 | €0.59M | €2.6k | €0 | — |

**Observations:**

- P1 and P2 hold 21% of customers but **74% of the expected value loss** and 96% of the budget.
- Targeting only the high-priority group keeps about 95% of the value saved by contacting the whole portfolio.
- P3 has the highest ROI (7.0×) because it costs only €3 per customer, but its absolute value is small (€63k). Run it as an automated journey next to the main campaign.

![Priority levels](result/merged/08_priority_overview.png)

---

## 3. Segments and personas

### 3.1 Persona naming

The Model team selected K-Means with 20 features and k = 2. Personas are assigned from the cluster means (`segment_analysis._persona`):

1. most members are dormant (`is_dormant`: more than 60 days without a transaction) → *Dormant Customers*;
2. otherwise, logins and transactions per month are both within ±10% of the portfolio average → *Mainstream Active Customers*;
3. otherwise, named by whether logins and transactions are above or below the average.

| Cluster | Evidence | Persona |
|---|---|---|
| 0 | 98.5% dormant; logins 72% and transactions 63% below average | **Dormant Customers** |
| 1 | 0.5% dormant; logins and transactions about 4% above average | **Mainstream Active Customers** |

The previous names (*Engaged* / *Disengaged*) no longer fit: a group holding 95% of customers is close to the average by construction.

![Persona naming rule](result/merged/03_persona_naming_rule.png)

### 3.2 Segment profiles

| Metric | Mainstream Active | Dormant |
|---|---|---|
| Customers | 9,462 (95%) | 538 (5%) |
| Days since last transaction | 5.8 | **167.9** |
| App logins / month | 17.5 | **4.8** |
| Transactions / month | 13.0 | **4.6** |
| Transaction value / month | €2,170 | €829 |
| Last 3 months' transactions vs earlier months | 0.96× | **0.19×** |
| Complaints / 12 months | 0.75 | 0.70 |
| Complaint satisfaction (CSAT, 1–5) | 3.4 | 3.0 |
| `active_member` (Kaggle) | 54% | **0%** |
| Age / tenure | 38.9 / 5.0 | 39.9 / 5.1 |
| Balance / salary | €76.3k / €99.8k | €79.2k / €104.9k |
| Products / has credit card | 1.53 / 70% | 1.49 / 73% |

Dormant customers look like everyone else in age, balance, salary and products. What separates them is that they **stopped using the account while leaving their money in it**.

### 3.3 Churn × CLV by segment

| Persona | Predicted churn | % high-risk customers | Margin/year | Avg CLV | % of total CLV | Expected value loss | % of value loss | High-priority customers | Budget |
|---|---|---|---|---|---|---|---|---|---|
| Mainstream Active Customers | 18.9% | 17.9% | €1,216 | **€2,890** | 96.8% | €6.31M | **89.3%** | 1,847 | €214.3k |
| Dormant Customers | **43.1%** | **48.1%** | €1,220 | €1,665 | 3.2% | €0.75M | 10.7% | 218 | €26.2k |

The margin is the same in both groups, so the CLV gap comes entirely from churn risk. A dormant customer is 2.3 times as likely to leave, and **41% of dormant customers are high priority, against 20% of mainstream customers**.

### 3.4 Further split by balance

| Group | Customers | Avg balance | Predicted churn | % of total CLV | % of expected value loss | High-priority customers |
|---|---|---|---|---|---|---|
| **Mainstream + has balance** | 6,028 | €119.8k | 22.5% | 93.8% | **88.5%** | **1,758** |
| **Dormant + has balance** | 355 | €120.0k | **46.8%** | 3.1% | 10.6% | 212 |
| Mainstream + zero balance | 3,434 | €0 | 12.6% | 3.0% | 0.9% | 89 |
| Dormant + zero balance | 183 | €0 | 35.9% | 0.0% | 0.1% | 6 |

- **99% of the expected value loss sits in the two groups with a balance.**
- *Dormant + has balance* is the most concentrated target: 355 customers, 60% of them high priority.
- Dormant customers without a balance are likely to leave, but there is almost no value to protect.

### 3.5 Churn factors within the segments

Average predicted churn by factor, and the share of customers classed as high priority. "—" means fewer than 30 customers.

| Factor | Overall | Mainstream | Dormant | High-priority share |
|---|---|---|---|---|
| Germany | **31.4%** | 29.7% | 56.0% | 42.1% |
| France | 16.3% | 15.1% | 38.2% | 13.1% |
| Spain | 16.8% | 15.8% | 35.8% | 14.3% |
| Age ≤ 30 | 8.2% | 7.9% | 15.6% | 6.6% |
| Age 31–40 | 12.0% | 11.3% | 26.3% | 10.1% |
| Age 41–50 | **33.4%** | 31.4% | 59.4% | 39.8% |
| Age 51–60 | **53.5%** | 50.6% | **90.7%** | 55.2% |
| Age > 60 | 26.7% | 25.1% | — | 26.5% |
| Female / Male | 24.2% / 16.9% | 22.7% / 15.8% | 48.7% / 37.3% | 25.2% / 16.9% |
| 1 product | 27.3% | 25.6% | 52.6% | 29.2% |
| 2 products | **8.0%** | 7.6% | 17.9% | 6.4% |
| 3 / 4 products | **80.3% / 91.9%** | 79.3% / 91.2% | — | 85.7% / 98.3% |
| No complaint | 15.0% | 13.7% | 36.6% | 14.4% |
| 1 / 2 complaints | 21.3% / 30.1% | 20.0% / 28.6% | 45.5% / 55.0% | 22.0% / 33.5% |
| 3+ complaints | **40.1%** | 38.7% | — | 42.3% |
| CSAT ≤ 2 | **40.9%** | 39.2% | 59.2% | 44.1% |
| CSAT 4–5 | 12.9% | 12.4% | — | 10.9% |
| Transactions declining | 24.3% | 22.3% | 43.1% | 24.5% |
| Transactions rising / stable | 14.9% | 15.0% | — | 15.7% |

- **Dormancy adds to every other risk factor.** In every comparable group, dormant customers have higher predicted churn than mainstream customers. The highest is dormant customers aged 51–60, at 90.7% (56 customers).
- Of the 2,065 high-priority customers, **51% are in Germany**, **66% are aged 41–60**, **72% hold a single product** and **64% complained in 2025** (48% in the whole portfolio).
- **Complaint quality matters, not only the count.** Customers whose complaints were handled well (CSAT above 4) churn at 12.9%, below customers with no complaint. With CSAT of 2 or less the figure is 40.9%.
- **Falling transactions now point the expected way.** In the previous data, declining customers had lower predicted churn, so the report advised against using the trend. That advice no longer applies. The signal is strongest when the last 3 months fall to 60% of earlier activity or less: 28.7% churn even among mainstream customers.
- **Holding 2 products is the safest level** (8.0%). The 80–92% for customers with 3–4 products is a known anomaly of the Kaggle dataset and should not be read as "selling more products increases churn".

![Churn drivers](result/merged/15_churn_drivers.png)

These are patterns in the model's predictions, not proven causes.

---

## 4. High-priority customers

### 4.1 Risk × Value matrix

- **Risk:** High when p ≥ 0.35; Medium when 0.15 ≤ p < 0.35; Low when p < 0.15.
- **Value:** based on `clv_potential`. High when ≥ P75 (€4,880); Low when < P25 (€233); Medium otherwise.

| Risk \ Value | High | Medium | Low |
|---|---|---|---|
| **High** | **555 → P1** | 1,025 → P2 | 374 → P3 |
| **Medium** | 486 → P2 | 817 → P3 | 302 → P4 |
| **Low** | 1,459 → P3 | 3,158 → P4 | 1,824 → P4 |

**High-priority customers** = P1/P2 with `expected_net_benefit > 0`. **2,065 customers** meet this condition (555 P1 and 1,510 P2; 1 P2 customer is excluded because the cost exceeds the benefit).

Distribution by segment:

| Persona | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| Mainstream Active Customers | 489 (5%) | 1,359 (14%) | 2,498 (26%) | 5,116 (54%) |
| Dormant Customers | 66 (12%) | 152 (28%) | 152 (28%) | 168 (31%) |

### 4.2 Top 10 priority customers

| Rank | Customer ID | Persona | Country | Age | Products | Balance | p churn | Potential CLV | Retention cost | Expected net benefit |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 15757408 | Mainstream Active Customers | Spain | 38 | 3 | €250.9k | 0.97 | €9,501 | €240 | €2,522 |
| 2 | 15599329 | Mainstream Active Customers | France | 49 | 4 | €195.2k | 0.94 | €7,767 | €240 | €1,953 |
| 3 | 15721658 | Mainstream Active Customers | Spain | 56 | 2 | €209.8k | 0.91 | €7,933 | €240 | €1,926 |
| 4 | 15704442 | Mainstream Active Customers | France | 53 | 4 | €169.4k | 0.97 | €6,932 | €240 | €1,783 |
| 5 | 15609824 | Dormant Customers | France | 41 | 3 | €176.8k | 0.98 | €6,849 | €240 | €1,783 |
| 6 | 15586674 | Mainstream Active Customers | Spain | 58 | 1 | €216.1k | 0.84 | €8,022 | €240 | €1,781 |
| 7 | 15620570 | Mainstream Active Customers | France | 43 | 1 | €202.4k | 0.90 | €7,425 | €240 | €1,761 |
| 8 | 15623314 | Mainstream Active Customers | Germany | 59 | 1 | €190.4k | 0.93 | €7,110 | €240 | €1,749 |
| 9 | 15743817 | Mainstream Active Customers | Germany | 40 | 3 | €174.1k | 0.94 | €7,022 | €240 | €1,748 |
| 10 | 15801559 | Mainstream Active Customers | Germany | 41 | 3 | €181.5k | 0.91 | €7,205 | €240 | €1,732 |

All ten have balances above €165k, and all but one are aged 40 or older. Nine of the ten are *Mainstream Active*: an active customer is not necessarily a safe one. **Contact lists should therefore be drawn from the customer ranking, not from the segment.**

The full list is in `customer_intelligence/outputs/merged/high_priority_customers.csv`.

---

## 5. Retention strategy recommendations

### 5.1 By segment

| Persona | Goal | Strategy | Suggested incentive | Channel |
|---|---|---|---|---|
| **Dormant Customers** | Win customers back before they leave with their balance | Ask why they stopped; resolve past complaints; then give a reason to use the account again. Only for customers with a balance | Reactivation bonus on first transactions, fee waiver, better savings rate if the balance stays | Phone for P1; email + SMS for the rest (they rarely open the app) |
| **Mainstream Active Customers** | Find and keep the at-risk customers inside a mostly healthy base | Target by churn score; early-warning trigger on falling transactions; fast complaint resolution; second product for single-product customers | Savings rate bonus, salary-transfer bonus, bundled second product | Personalised in-app offers; RM calls for P1 |

### 5.2 By action group

1. **Mainstream + has balance, high priority** (1,758 customers). **The main campaign**, since this balance group carries 88% of the expected value loss. Use RMs for P1 and digital offers for P2.
2. **Dormant + has balance** (355 customers, 212 high priority). **A small, separate win-back campaign.** Modelled ROI for high-priority dormant customers is 5.3×, against 4.3× for mainstream, but it assumes dormant customers respond as well as active ones (section 7). Pilot it first.
3. **Zero-balance customers** (3,617 customers, under 1% of the expected value loss). **Low-cost automated channels only.** The goal is to turn them into depositors.

Actions on specific risk factors:

- **Early-warning trigger:** flag a customer when the last 3 months' transactions fall to 60% of earlier activity or less, well before 60 days of silence makes them dormant. Today that flags 1,240 mainstream customers, 383 of them high priority.
- **Complaint recovery:** follow up every complaint rated 2 or lower (709 customers, 40.9% predicted churn), starting with customers who have a balance.
- **Germany:** predicted churn is about double that of France and Spain, and Germany makes up 51% of the high-priority list. Investigate the causes and set a separate retention budget.
- **Single-product customers:** 27.3% predicted churn, vs 8.0% with 2 products. Test cross-selling a second product.
- **Customers with 3–4 products:** 80–92% predicted churn. Review their experience and **do not push further cross-selling**.

---

## 6. Rollout priorities

1. Start with the **555 P1 customers**: about €133k in cost, €2.11M of expected value loss, about €633k expected value saved.
2. Then run a digital campaign for the **1,510 high-priority P2 customers**: about €97k in cost, about €619k expected value saved, ROI 5.4×.
3. Put P3 into an automated journey; keep P4 on standard communication.
4. Set up a **control (hold-out) group** in each priority level, and separately for dormant customers, to measure the real save rate. If actual save rates are half of those assumed, the campaign's ROI falls from 4.4× to 1.7×.

---

## 7. Limitations

1. **The behavioural data is generated, partly from the churn label itself** (`data/README.md`). The churn signals in complaints, CSAT, dormancy and transaction trend are therefore built into the simulation to some extent. They show how the method works; they are not evidence about real customers.
2. **The segmentation separates only a 5% group.** The remaining 95% is one mixed segment. The report compensates by splitting by balance and risk factors, but those groups are not outputs of the clustering model. The Model team's results also include k = 3 configurations, which may be worth reviewing if a finer segmentation is needed.
3. **Save rates are the same for dormant and active customers.** Dormant customers are probably harder to win back, so their ROI may be overstated.
4. **All churn rates are predictions.** The campaign's actual churn by priority level should be measured to validate the results.
5. **The Kaggle churn label has no time frame.** The report treats the predicted probability as churn within 1 year. Under a different interpretation the risk-adjusted CLV would change; `clv_potential` and the priority ranking would not.
6. **The business assumptions** (margin, costs, save rates) have not been calibrated with real data.

---

## 8. Outputs

| File | Contents |
|---|---|
| `data/processed/customer_intelligence_merged.csv` | Customer Intelligence dataset (10,000 rows): profile, behaviour, segment, persona, churn probability, CLV, priority level, cost and recommended action for each customer |
| `customer_intelligence/outputs/merged/kpi_summary.csv` | Portfolio and campaign KPIs |
| `customer_intelligence/outputs/merged/segment_profiles.csv` | Profiles of the 2 segments |
| `customer_intelligence/outputs/merged/segment_recommendations.csv` | Strategy by persona |
| `customer_intelligence/outputs/merged/high_priority_customers.csv` | 2,065 high-priority customers, ranked |
| `customer_intelligence/outputs/merged/priority_summary.csv` | Summary and ROI by P1–P4 |
| `customer_intelligence/result/merged/` | 15 charts |

Files in `customer_intelligence/outputs/` are excluded by `.gitignore` (`*.csv`). Re-run the pipeline to create them.

The pipeline re-fits the Model team's selected configurations rather than loading their checkpoints: their classifier checkpoint was trained on 80% of these same customers with class weights, and the saved files only load under the scikit-learn version that wrote them. The re-fitted clusters match the checkpoint labels for all 10,000 customers. If the Model team selects a new configuration, re-running the pipeline picks it up from their results files.
