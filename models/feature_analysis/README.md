# Feature Analysis

## Overview

Before training the models, we study the data to understand the distribution, range, missing values and relationships between features. This helps us decide which features should be kept and how they should be processed.

The final dataset contains 10,000 customers and 61 columns. After removing customer IDs, dates, the churn label, RFM scores and other columns that are not used for training, we have 52 candidate features.

## Missing values

Some features have missing values because of the way customers use banking services. For example, customers who have never made a complaint do not have a complaint resolution time or a customer satisfaction score. Customers with a short account history may also have missing transaction trends.

The following missing rates are calculated on the training set.

| Feature | Missing rate |
|---|---:|
| Average pending days | 94.31% |
| Average resolution days | 53.93% |
| Average CSAT score | 53.93% |
| Transaction H2/H1 ratio | 2.39% |
| Transaction Q4/Q3 ratio | 1.25% |
| Last three months transaction ratio | 0.90% |
| Last three months login ratio | 0.90% |
| Transaction trend slope | 0.88% |
| Login trend slope | 0.88% |
| Balance trend slope | 0.88% |
| Transaction variation | 0.88% |

We keep these customers because missing values do not always indicate data errors. Median imputation and missing value indicators are used where appropriate.

## Feature distributions

The features have different ranges and distributions. Balance and estimated salary have much larger values than transaction counts, age and customer satisfaction scores.

Some features also have highly skewed distributions. Recency has a skewness of 4.50, transaction variation has a skewness of 3.13, and the last three months login ratio has a skewness of 7.36.

These differences can affect distance-based models such as K-Means and E-Means. We test log transformation, percentile clipping, StandardScaler and RobustScaler to reduce their effects.

Scaling is also used for Logistic Regression and PCA.

## Correlation analysis

We use Spearman correlation to find features that contain similar information. Spearman correlation can measure relationships between variables even when their relationship is not linear.

An absolute correlation above 0.85 is used as a rule for checking redundant features.

| Feature pair | Absolute correlation |
|---|---:|
| Unresolved complaints and open complaint flag | 0.9999 |
| Total transactions and successful transactions | 0.9998 |
| Total complaints and monthly complaints | 0.9976 |
| Annual transaction amount and monthly amount | 0.9846 |
| Annual transactions and monthly transactions | 0.9789 |
| Estimated salary and average payment | 0.9739 |
| Net cash flow and balance trend | 0.9214 |
| Login trend and recent login ratio | 0.8788 |

Highly correlated features may give the same information too much weight during clustering. They can also increase model size and make classification results harder to explain.

However, correlation alone is not enough to decide whether a feature should be removed. We compare the full feature set with smaller feature sets during model evaluation.

## Feature selection

Clustering and classification use different feature selection methods because they have different goals.

Clustering uses customer information and behavior without using the churn label. Classification uses both correlation analysis and model-based feature importance to find useful predictors.

The analysis is available in [analyze_features.ipynb](analyze_features.ipynb).
