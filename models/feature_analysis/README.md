# Feature Analysis

The results below are from the completed experiments on the supplied dataset. Generated files are not included in this package. Run the notebooks and scripts to reproduce the results and create checkpoints.


Before training, we examine missing values, data distributions and correlations. Some missing values have a clear business meaning. For example, a customer with no resolved complaint does not have a resolution time or a customer satisfaction (CSAT) score. A customer with a short account history may not have enough records to calculate a trend. Therefore, removing every row with missing values would remove useful customers and could change the population.

| Feature (training data) | Missing rate |
| --- | --- |
| Average pending days | 94.31% |
| Average resolution days | 53.93% |
| Average CSAT score | 53.93% |
| Transaction H2/H1 ratio | 2.39% |
| Transaction Q4/Q3 ratio | 1.25% |
| Transaction and login last-three-month ratios | 0.90% each |
| Transaction, login and balance trend slopes; transaction CV | 0.88% each |

We also find skewed distributions. In the training set, recency has a skewness of 4.50, transaction variation has a skewness of 3.13, and the last-three-month login ratio has a skewness of 7.36. Some customers have much higher values than most other customers. This is important for distance-based clustering because a small number of large values can strongly affect distances. We therefore test log transformation, percentile clipping and different scaling methods.

Several features provide nearly the same information. We use the absolute Spearman correlation because it measures whether two variables tend to move in the same order, even when their relationship is not linear. A correlation above 0.85 is used as a practical rule for checking redundant numerical features. It is a chosen threshold, not a statistical significance test.

| Feature pair (training set) | Absolute Spearman correlation |
| --- | --- |
| Unresolved complaints / open complaint flag | 0.9999 |
| Total transactions / successful transactions | 0.9998 |
| Total complaints / average monthly complaints | 0.9976 |
| Annual amount / average monthly amount | 0.9846 |
| Annual transactions / average monthly transactions | 0.9789 |
| Estimated salary / average payment | 0.9739 |
| Net cash flow / balance trend | 0.9214 |
| Login trend / last-three-month login ratio | 0.8788 |

Keeping all highly related features may give the same type of information too much weight in clustering. In classification, redundant features can also increase the model size and make results harder to explain. However, a high correlation does not mean that one feature is always useless. For example, salary and average payment are different business concepts even though they are strongly related in this generated dataset. We compare full and reduced feature sets rather than assuming that removing features will always improve the result.

## Files

- [analyze_features.ipynb](analyze_features.ipynb): analysis code and tables.
- [Clustering feature selection](../clustering/feature_selection.ipynb): unsupervised selection.
- [Classification feature selection](../classification/feature_selection.ipynb): supervised selection.
