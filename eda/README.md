# Exploratory data analysis

This module studies customer profiles, activity patterns, service quality and customer value. The findings guide feature engineering, model selection and retention analysis.

## Main findings

The dataset contains 10,000 customers with a churn rate of 20.37%. Churn has nonlinear relationships with age, product count and activity status. Customers with one, two and three or more products have churn rates of 27.7%, 7.6% and 85.9%, respectively. These patterns support the use of engineered features and tree-based models.

Average transactions fall by 23.2% among churners from Q1 to Q4, compared with 6.8% among retained customers. Churn also increases from 14.7% among customers without complaints to 43.5% among those with three or more complaints.

RFM analysis shows that less active customers may still hold considerable account balances. This motivates the use of customer lifetime value rather than transaction activity alone.

These findings guide several modeling decisions:

- Balanced class weights and ranking metrics for imbalanced data.
- Age groups, product groups and interaction features.
- Activity trends and recent activity ratios.
- Correlation filtering to reduce redundant information.
- Customer targeting based on both churn risk and customer value.

Behavioral records are simulated, so these findings describe the generated population rather than independently observed banking behavior.

## Notebooks

| Notebook | Content |
| --- | --- |
| [01_eda_kaggle.ipynb](01_eda_kaggle.ipynb) | Original customer profiles |
| [02_eda_behavior.ipynb](02_eda_behavior.ipynb) | Generated banking behavior |
| [03_churn_drivers.ipynb](03_churn_drivers.ipynb) | Churn drivers and interactions |
| [04_behavior_timing.ipynb](04_behavior_timing.ipynb) | Activity changes over time |
| [05_complaints_service.ipynb](05_complaints_service.ipynb) | Complaints and service quality |
| [06_value_rfm.ipynb](06_value_rfm.ipynb) | RFM and customer value |
| [07_data_reliability.ipynb](07_data_reliability.ipynb) | Data quality checks |
| [08_traditional_baselines.ipynb](08_traditional_baselines.ipynb) | RFM and WoE scorecard comparison |

Run the notebooks after preparing the data:

```bash
python -m jupyter lab eda
```

Run the traditional baseline notebook after model training to compare its results with the selected classifier.

Detailed findings, statistical tests and figures are available in Sections 3 and 4.3 of the [final report](../docs/Business%20Analytics-1.pdf).
