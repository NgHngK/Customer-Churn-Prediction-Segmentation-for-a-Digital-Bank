# Exploratory data analysis

The exploratory analysis studies the customer base, churn patterns, changes in activity, service quality and customer value. Its purpose is to identify useful features and guide model design. Profile variables and churn labels come from Kaggle, whereas transactions, logins and complaints are simulated. Findings based on these generated records describe the simulation, not real customer behavior.

## Main findings

The churn rate is 20.37%, so predicting no churn would achieve 79.63% accuracy without finding any churners. Age, product ownership and activity show non-linear relationships with churn. The churn rate is 27.7% for customers with one product, 7.6% for two products and 85.9% for three or four. Adjusted logistic regression shows interactions between age and activity, and between balance and product count. Both remain significant after correction for multiple tests (p < 0.001).

| Customer group | Customers | Churn rate | Share of churners |
| --- | ---: | ---: | ---: |
| Three or four products | 326 | 85.9% | 13.7% |
| Age 50+ and inactive | 484 | 82.2% | 19.5% |
| Age 40+ with one product | 2,231 | 45.2% | 49.5% |
| No transaction for more than 60 days | 579 | 43.5% | 12.4% |
| Open complaint | 551 | 38.3% | 10.4% |
| Strong activity decline (at least 6% per month) | 2,078 | 33.5% | 34.2% |

Groups may overlap. The last three use simulated activity. Average transactions fell by 23.2% from Q1 to Q4 among churners and by 6.8% among retained customers. Customers whose activity dropped and recovered had a churn rate of 18.2%, compared with 34.1% for customers whose activity stayed low. Churn rises from 14.7% among customers with no complaint to 43.5% among those with three or more complaints. Longer waits are associated with lower satisfaction (Spearman -0.59).

## RFM analysis

| Segment | Customers | Churn rate | Share of spending | Balance lost per customer |
| --- | ---: | ---: | ---: | ---: |
| Champions | 1,540 | 15.0% | 28.7% | €14,400 |
| High value, cooling | 1,242 | 17.7% | 20.3% | €17,000 |
| Average | 4,509 | 18.1% | 40.8% | €17,000 |
| Recent, low value | 847 | 21.3% | 3.3% | €17,700 |
| Hibernating | 1,862 | 31.6% | 6.9% | €27,200 |

Balance lost is the total year-end balance of churners in a segment divided by all customers in that segment. RFM describes transaction activity, but it does not account for the value of deposits. This motivates the later use of CLV.

These findings guide the use of class weights, age and product groups, activity trends, interaction features, tree-based models and correlation filtering. They also motivate ranking by expected loss rather than churn probability alone. Associations do not establish the effect of a retention action.

## Notebooks

| Notebook | Content |
| --- | --- |
| [01_eda_kaggle.ipynb](01_eda_kaggle.ipynb) | Original customer profiles |
| [02_eda_behavior.ipynb](02_eda_behavior.ipynb) | Generated banking behavior |
| [03_churn_drivers.ipynb](03_churn_drivers.ipynb) | Churn drivers and interactions |
| [04_behavior_timing.ipynb](04_behavior_timing.ipynb) | Changes in activity over time |
| [05_complaints_service.ipynb](05_complaints_service.ipynb) | Complaints and service quality |
| [06_value_rfm.ipynb](06_value_rfm.ipynb) | RFM and customer value |
| [07_data_reliability.ipynb](07_data_reliability.ipynb) | Data quality and reliability |
| [08_traditional_baselines.ipynb](08_traditional_baselines.ipynb) | RFM and WoE scorecard benchmarks |

Run `python -m jupyter lab eda` from the project root after preparing the data. The first seven notebooks describe the data; run the last notebook after feature selection and model training to compare the baselines with the selected classifier. See Sections 3 and 4.3 of the [final report](../docs/Business%20Analytics-1.pdf).
