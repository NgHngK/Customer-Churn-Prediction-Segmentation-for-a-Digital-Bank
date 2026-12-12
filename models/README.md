# Model Development

**Owner:** Hưng

## 1. Overview

This part of the project focuses on customer segmentation and churn prediction. We use the original Kaggle dataset together with synthetic behavioral data, including transaction history, app usage and customer complaints.

## 2. Clustering

We implement K-Means and E-Means to group customers based on their banking behavior. The selected features describe transaction frequency, transaction amount, recency, app login frequency, mobile usage, transaction trends and complaints.

One of the main problems is that the elbow method does not give a clear optimal number of clusters. Some features also have skewed distributions, extreme values and high correlations.

To handle these problems, we:

- Apply log transformation to skewed features.
- Clip extreme values at the 1st and 99th percentiles without removing customers.
- Compare StandardScaler and RobustScaler.
- Reduce the weights of highly correlated features.
- Test different values of k from 2 to 12.

We use Silhouette Score, Davies-Bouldin Index, MSE, cluster stability and cluster size to evaluate the results. We also check whether removing the complaint feature changes the customer groups.

The selected method is K-Means with log transformation, percentile clipping and StandardScaler.

### Results

- Number of clusters: 2
- Silhouette Score: 0.2106
- Davies-Bouldin Index: 1.7575
- Cluster stability (ARI): 0.9941

The two customer groups are:

- High engagement: 5,464 customers, with a churn rate of 15.61%.
- Low engagement: 4,536 customers, with a churn rate of 26.10%.

The low Silhouette Score shows that the two groups still overlap. However, the high stability score shows that the grouping is consistent across different samples.

E-Means is implemented but has not been tested because the required FAISS module was unavailable during the experiments.

## 3. Classification

We implement Logistic Regression, Random Forest and XGBoost to predict whether a customer will churn. We also use Random Forest for feature selection and test whether keeping fewer features improves model performance.

The main problems are class imbalance, missing values and differences in feature distributions. Only 20.37% of customers belong to the churn class.

We handle these problems using class weights, median imputation, missing value indicators, log transformation, StandardScaler and One-Hot Encoding. Preprocessing and feature selection are fitted on the training set to avoid data leakage.

We compare two feature sets using the same 80/20 train-test split: the original Kaggle features and the merged features with synthetic behavioral data.

### Results

ROC-AUC scores:

| Model | Kaggle | Merged |
|---|---:|---:|
| Logistic Regression | 0.7772 | 0.7752 |
| Random Forest | 0.8534 | 0.8550 |
| Random Forest with feature selection | 0.8327 | 0.8566 |
| XGBoost | 0.8715 | 0.8731 |

XGBoost achieves the highest ROC-AUC on the merged dataset:

- Accuracy: 81.10%
- Precision: 52.41%
- Recall: 77.40%
- F1-score: 0.6250
- ROC-AUC: 0.8731
- PR-AUC: 0.7197

The synthetic features provide only a small improvement in ROC-AUC. This is reasonable because the synthetic behavior is generated from existing customer information and does not represent real observed transactions.

## 4. How to run

Run clustering/main.py for customer segmentation and classification/main.py for churn prediction. Both scripts display their results and charts automatically.

All evaluation results and customer segment profiles are stored in results.json.
