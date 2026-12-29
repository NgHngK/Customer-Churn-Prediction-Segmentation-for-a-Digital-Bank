# Customer intelligence and retention

Churn prediction alone does not tell the bank which customers to contact first. This module combines churn risk, customer segments, customer lifetime value (CLV) and the expected cost and benefit of retention actions. The aim is to direct limited resources toward customers with the greatest expected loss and a positive expected benefit from contact.

## Inputs and model scores

The main input is `data/final/final_features.csv`. The module also checks the method on `data/raw_synthetic/customer_master_clean.csv`, an earlier standalone synthetic dataset. The main dataset assumes an annual churn horizon, while the standalone dataset uses a quarterly horizon. The two datasets are analyzed separately.

The offline pipeline reads the selected model configurations from the modeling results and refits the chosen XGBoost classifier and K-Means clustering model on each dataset. The classifier fits the training customers and scores the full dataset. Clustering uses all customers. The deployment service instead loads the saved model checkpoints for the main dataset.

Balanced class weights change the prior probability of churn seen during training. We retain the raw model output as `churn_score` and adjust it using the training churn rate `pi`:

```text
p = (score * pi) / (score * pi + (1 - score) * (1 - pi))
```

The adjusted output is stored as `churn_probability`. This adjustment preserves rankings and reduces the mean estimated churn probability to 18.7% for the main dataset. On the 2,000 test customers, the Brier score falls from 0.1187 to 0.0901, compared with 0.1621 for the constant training churn rate. It does not fully remove calibration error.

| Risk group (400 test customers each) | Mean adjusted risk | Observed churn |
| --- | ---: | ---: |
| 1 (lowest) | 1.3% | 2.0% |
| 2 | 3.4% | 4.5% |
| 3 | 7.6% | 6.8% |
| 4 | 19.2% | 19.3% |
| 5 (highest) | 61.4% | 69.3% |

## Customer lifetime value

The project assumes an annual margin based on balance, settled spending, product count, card ownership and service costs. All financial inputs are in euros.

```text
annual_margin = max(0, 0.015 * balance + 0.0025 * annual_spending
                       + 40 * (products - 1) + 30 * credit_card
                       - 25 - 15 * annual_complaints)
annual_retention = (1 - p) ** periods_per_year
CLV(r) = annual_margin * sum((r / 1.10) ** t for t = 1 to 5)
potential_CLV = CLV(0.85)
expected_loss = p * potential_CLV
```

The main dataset uses one period per year, and the standalone dataset uses four. Risk-adjusted CLV uses the customer's annual retention probability. Potential CLV uses a common annual retention rate of 85% so that expected loss does not count the same risk twice. The five-year horizon, 10% discount rate, margins and costs are assumptions, not bank estimates.

## Customer targeting

On the 2,000 test customers, we compare targeting strategies at the same contact limit of 400 customers. The metric is the share of the actual churners' potential CLV represented by the selected contact list.

| Strategy | Share of churners' value captured |
| --- | ---: |
| Churn probability × potential CLV | 80.5% (95% CI 76.1–84.4%) |
| Churn probability only | 70.9% |
| Potential CLV only | 38.5% |
| Segment only | 24.4% |

The gain over risk alone is 9.6 percentage points (95% CI 5.3–12.9). Intervals use 1,000 bootstrap samples. This result shows how much value is covered by the contact list, not how much an actual campaign would save.

## Customer segments

The four segments are described in the [clustering README](../models/clustering/README.md). Here we focus on predicted churn, customer value and retention priorities.

| Segment | Predicted churn | Annual margin | Avg. risk-adjusted CLV | Total expected loss | High priority |
| --- | ---: | ---: | ---: | ---: | ---: |
| Engaged Core | 10.9% | €1,293 | €3,691 | €1.16M | 340 |
| Light-use | 14.1% | €1,173 | €3,050 | €2.05M | 577 |
| Declining | 29.2% | €1,198 | €2,177 | €2.62M | 811 |
| Dormant | 41.0% | €1,223 | €1,775 | €0.75M | 224 |

Declining customers make up 26.2% of the portfolio and about 40% of expected loss. They still use their accounts, making them a useful group for testing early retention actions. Dormant customers have the highest churn rate but account for a smaller share of expected loss.

## Retention priorities and expected returns

Medium risk begins at 15% and high risk at 35%. Potential CLV is divided into high, middle and low value using the upper and lower quartiles. The risk-value matrix assigns customers to four priority levels.

| Risk | High value | Middle value | Low value |
| --- | --- | --- | --- |
| High | P1 (536) | P2 (987) | P3 (341) |
| Medium | P2 (430) | P3 (733) | P4 (293) |
| Low | P3 (1,534) | P4 (3,280) | P4 (1,866) |

| Tier | Contact | Contact cost | Incentive | Assumed save rate |
| --- | --- | ---: | --- | ---: |
| P1 | Relationship manager | €40 | 10% of margin (€20–200) | 30% |
| P2 | Targeted digital offer | €8 | 5% of margin (€10–60) | 20% |
| P3 | Automated message | €3 | None | 5% |
| P4 | Routine contact | €0.50 | None | 0% |

Expected value saved equals expected loss multiplied by the assumed save rate. Expected net benefit subtracts contact and incentive costs. Net ROI is total net benefit divided by total cost. High-priority customers must belong to P1 or P2 and have positive expected net benefit.

| Priority | Customers | Mean risk | Expected loss | Cost | Gross value saved | Net ROI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 536 | 64.0% | €1,944k | €128.6k | €583.2k | 3.53 |
| P2 | 1,417 | 52.4% | €2,905k | €91.0k | €581.1k | 5.39 |
| P3 | 2,608 | 18.5% | €1,170k | €7.8k | €58.5k | 6.48 |
| P4 | 5,439 | 5.5% | €564k | €2.7k | €0 | — |
| High priority | 1,952 | 55.6% | €4,849k | €219.6k | €1,164.3k | 4.30 |

One P2 customer has negative expected net benefit and is excluded from the high-priority list. The selected group accounts for about 74% of portfolio expected loss. Under the baseline assumptions, the campaign would retain about 251 customers and provide a net benefit of €944.7k.

Recommendations also use the segment and customer profile. P1 receives personal contact, P2 a digital offer, P3 engagement messages and P4 routine communication. Engaged Core customers receive loyalty offers; Light-use customers receive suitable product or salary-transfer offers; Declining customers receive service recovery and targeted offers; Dormant customers receive reactivation offers. Existing product holdings and open complaints can override these rules. These actions are proposed, not proven interventions.

## Robustness and sensitivity

The portfolio estimates include training customers. As a check reported in the final report, replacing their scores with out-of-fold predictions gives 1,926 high-priority customers, €213.4k cost, €1,123.1k gross savings and net ROI of 4.26. About 92% of the original contact list remains.

| Scenario | Estimated net ROI |
| --- | ---: |
| Baseline | 4.30 |
| Save rates reduced by half | 1.66 |
| Contact and incentive costs reduced by half | 9.60 |

Across the reported sensitivity tests, at least 94% of the original high-priority group remains. The fixed contact group breaks even when gross savings reach about 19% of the baseline estimate. This corresponds to save rates of roughly 5.7% for P1 and 3.8% for P2 if both fall proportionally.

The earlier standalone dataset provides a separate method check. The following results are from the Customer Intelligence comparison, not the main classification test. They use different data and a different churn horizon, so financial amounts should not be compared directly.

| Measure | Main dataset | Standalone synthetic |
| --- | ---: | ---: |
| Average annual margin | €1,216 | €562 |
| Average risk-adjusted CLV | €2,928 | €913 |
| Total expected loss | €6.58M | €1.85M |
| High-priority customers | 1,952 | 1,426 |
| Estimated campaign cost | €219.6k | €77.0k |
| Estimated gross value saved | €1.164M | €214k |
| Net ROI | 4.30 | 1.78 |
| Value captured at 20% contact limit (risk × value) | 80.5% | 59.7% |
| Net ROI with half the save rates | 1.66 | 0.56 |

The standalone comparison supports the method within another simulation; it is not external validation. Real retention effects should be measured with randomized trials, including a control group, full campaign costs and 12-month outcomes for the annual horizon.

## How to run

From the repository root, after model training or with the supplied model results:

```bash
python -m customer_intelligence.pipeline
python -m customer_intelligence.pipeline --data synthetic
python -m customer_intelligence.charts.export
python -m customer_intelligence.charts.export --data synthetic
python -m customer_intelligence.analysis.robustness
python -m customer_intelligence.charts.latex
```

The pipeline creates `data/processed/customer_intelligence_merged.csv` and `data/processed/customer_intelligence_synthetic.csv`, and writes KPI summaries, segment profiles, recommendations and priority lists to `customer_intelligence/outputs/<merged|synthetic>/`. Robustness tables are written to `outputs/robustness/`. The chart scripts write PNG and PDF figures to `reports/figures/` and `reports/latex/figures/`. The notebook [eda_customer_intelligence.ipynb](notebooks/eda_customer_intelligence.ipynb) provides an interactive analysis.

The main methods and results are described in Sections 5 and 6 of the [final report](../docs/Business%20Analytics-1.pdf). The code in `config.py` and `rules/` defines the business assumptions and rules.
