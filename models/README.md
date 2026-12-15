# Model Development

**Owner:** Hung

## Overview

This part of the project focuses on customer segmentation and churn prediction using the original Kaggle dataset and synthetic customer behavior data.

The final dataset contains 10,000 customers and 61 columns. We analyze the features before training to understand missing values, differences in feature ranges, skewed distributions and correlations.

Customer segmentation and churn prediction have different goals, so we use separate feature selection and preprocessing methods for each task.

## Feature analysis

We study the distribution and relationships between features using descriptive statistics and Spearman correlation.

Some features contain similar information, while others have missing values or highly skewed distributions. These problems can affect model performance, especially when the models depend on distances between customers.

We compare full, filtered and selected feature sets to measure the effect of feature selection.

More details are available in the [feature analysis folder](feature_analysis/README.md).

## Customer segmentation

We implement K-Means and E-Means to group customers based on their banking behavior and account characteristics.

We compare different feature sets, preprocessing methods and PCA configurations. The number of clusters ranges from 2 to 12.

A total of 242 clustering configurations are evaluated using Silhouette Score, Reference Silhouette, Davies-Bouldin Index, Calinski-Harabasz Index, Mean Squared Error, stability and cluster size.

The elbow method alone does not provide enough information to choose the number of clusters. We therefore consider several metrics and the size of the resulting customer groups.

The selected configuration is K-Means with 20 features, StandardScaler and K = 2.

| Metric | Result |
|---|---:|
| Silhouette Score | 0.4055 |
| Reference Silhouette | 0.3064 |
| Davies-Bouldin Index | 1.1298 |
| Stability | 0.9995 |
| Minimum cluster share | 5.38% |

The model identifies 538 customers with low banking activity and a churn rate of 44.05%. The remaining 9,462 customers have a churn rate of 19.02%.

This result can help the bank identify a small group of customers for reactivation and retention campaigns. However, the larger cluster may contain different customer types that are not separated by the current model.

E-Means also produces stable results in several configurations. Its results are included in the clustering comparison.

More details are available in the [clustering folder](clustering/README.md).

## Churn prediction

We implement Logistic Regression, Random Forest and XGBoost to predict customer churn.

We use correlation filtering and Permutation Importance to study the effect of feature selection. Class imbalance is handled using balanced sample weights.

The models are trained and evaluated using the same stratified 80/20 train-test split.

We compare eight feature and PCA configurations across three models, giving 24 classification experiments.

| Feature set | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Kaggle | 0.7772 | 0.8556 | 0.8715 |
| Full merged | 0.8778 | 0.8867 | 0.8869 |
| Filtered | 0.8764 | 0.8837 | 0.8883 |
| Selected | 0.8724 | 0.8846 | 0.8879 |

The table reports ROC-AUC scores.

XGBoost with 38 filtered features achieves the highest ROC-AUC of 0.8883 and PR-AUC of 0.7645.

Reducing the input from 52 to 17 original features maintains similar ROC-AUC performance. PCA reduces the number of input dimensions, but it also reduces classification performance in the tested configurations.

More details are available in the [classification folder](classification/README.md).

## Limitations

The synthetic behavioral features are generated using assumptions about customer behavior and churn. The results describe performance on the simulated dataset and need further evaluation using independent data before real-world use.

Clustering results also depend on feature selection, preprocessing and the chosen evaluation criteria.

## How to run

Install the required packages from the project root:

    python -m pip install -r models/requirements.txt

Run the notebooks and scripts in the following order:

1. `feature_analysis/analyze_features.ipynb`
2. `clustering/feature_selection.ipynb`
3. `clustering/main.py`
4. `clustering/ablation_study.ipynb`
5. `classification/feature_selection.ipynb`
6. `classification/main.py`
7. `classification/ablation_study.ipynb`

Run the Python scripts from the project root:

    python models/clustering/main.py
    python models/classification/main.py

The clustering and classification pipelines save their results separately.

- `clustering/results_clustering.json`
- `classification/results_classification.json`

The ablation notebooks read the saved results and display tables and charts without training the models again.
