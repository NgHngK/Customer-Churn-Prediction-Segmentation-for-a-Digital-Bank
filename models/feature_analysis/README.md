# Feature analysis

Before training, we examine the 52 candidate predictors in the 8,000 training customers. Customer ID, churn, the train-test indicator, two dates and four RFM outputs are excluded. The analysis focuses on missing values, skewed distributions and redundant information.

## Missing values and distributions

Some missing values have a clear business meaning. Customers without a resolved complaint have no resolution time or satisfaction rating. Customers with a short account history may not have enough data for a trend. Dropping all these customers would change the population, so missing values are handled during preprocessing.

| Feature (training data) | Missing rate |
| --- | ---: |
| Average pending days | 94.31% |
| Average resolution days | 53.93% |
| Average CSAT score | 53.93% |
| Transaction H2/H1 ratio | 2.39% |
| Transaction Q4/Q3 ratio | 1.25% |
| Transaction and login last-three-month ratios | 0.90% each |
| Transaction, login and balance trend slopes; transaction CV | 0.88% each |

Recency has skewness of 4.50, transaction variation 3.13 and the last-three-month login ratio 7.36. Extreme values can have a strong effect on distance-based clustering, so we compare log transformation, percentile clipping and scaling methods.

## Correlation analysis

We use absolute Spearman correlation because relationships need not be linear. A threshold of 0.85 is a practical rule for finding redundant numeric features, not a statistical significance test.

| Feature pair (training data) | Absolute Spearman correlation |
| --- | ---: |
| Unresolved complaints / open complaint flag | 0.9999 |
| Total transactions / successful transactions | 0.9998 |
| Total complaints / average monthly complaints | 0.9976 |
| Annual amount / average monthly amount | 0.9846 |
| Annual transactions / average monthly transactions | 0.9789 |
| Estimated salary / average payment | 0.9739 |
| Net cash flow / balance trend | 0.9214 |
| Login trend / last-three-month login ratio | 0.8788 |

Highly correlated features can give one type of information too much weight in clustering and make classification harder to explain. Correlation alone does not prove that a feature is useless, so both full and reduced feature sets are tested.

| Decision | Classification | Clustering |
| --- | --- | --- |
| Missing values | Median imputation with missing indicators | Median imputation |
| Skewness | Log transform nonnegative features with skewness > 2 | Same for log_clip and robust methods |
| Extreme values | No percentile clipping | Clip at 1st and 99th percentiles in log_clip and robust methods |
| Scaling | StandardScaler | StandardScaler or RobustScaler |
| Categories | One-hot encoding | Numeric features only |
| Redundancy | Spearman filtering and permutation importance | Spearman filtering and behavioral feature sets |
| Dimensionality | PCA experiments | PCA experiments |

Run [analyze_features.ipynb](analyze_features.ipynb) in Jupyter from the repository. See [classification feature selection](../classification/feature_selection.ipynb) and [clustering feature selection](../clustering/feature_selection.ipynb) for the task-specific procedures.
