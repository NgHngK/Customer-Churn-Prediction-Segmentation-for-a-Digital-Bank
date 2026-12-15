# Customer Segmentation

## 1. Overview

Customer segmentation aims to group customers with similar banking behavior. These groups can help the bank understand its customers and develop suitable services and retention strategies.

We compare K-Means and E-Means using different feature sets, preprocessing methods and numbers of clusters.

K-Means assigns customers to the nearest cluster center and updates the centers to reduce the distance between customers and their assigned centers. E-Means is included as an alternative clustering method for comparison.

## 2. Feature selection

We first select features that describe customer profiles, transaction behavior, app usage and customer complaints.

The churn label is excluded from training and feature selection. It is only used after clustering to describe the resulting customer groups.

We remove constant features and check highly correlated numerical features using an absolute Spearman correlation threshold of 0.85.

| Feature set | Number of features |
|---|---:|
| Kaggle | 7 |
| Behavior | 15 |
| Merged | 24 |
| Selected | 20 |
| Full numeric | 47 |
| Full filtered | 33 |

The selected business feature set contains 20 features. These features describe customer activity, recent transactions, transaction value, app usage, complaints, financial information and account characteristics.

We keep the full and reduced feature sets for comparison instead of assuming that fewer features will always produce better clusters.

## 3. Preprocessing

K-Means and E-Means depend on distances between customers. Features with large values can have too much influence on these distances if the data is not scaled.

We compare three preprocessing methods:

- Standard: median imputation and StandardScaler.
- Log and clip: log transformation, percentile clipping, median imputation and StandardScaler.
- Robust: log transformation, percentile clipping, median imputation and RobustScaler.

Log transformation helps reduce skewness. Percentile clipping limits the effect of extreme values without removing customers. RobustScaler uses the median and interquartile range, which makes it less sensitive to extreme values.

## 4. Finding the number of clusters

We test K values from 2 to 12.

The elbow method is useful for studying how the within-cluster squared distance decreases as the number of clusters increases. However, the curve does not always have a clear turning point. A gradual decrease makes it difficult to choose K using the elbow method alone.

The clustering search therefore uses several evaluation metrics.

- Silhouette Score measures how close customers are to their own cluster compared with other clusters. Higher values indicate better separation.
- Davies-Bouldin Index measures how similar clusters are to each other. Lower values are preferred.
- Calinski-Harabasz Index compares the separation between clusters with the variation within clusters. Higher values are preferred within the same evaluation space.
- Mean Squared Error measures the average squared distance from customers to their cluster centers. It helps us study cluster compactness, but it usually decreases when K increases.
- Stability uses the Adjusted Rand Index to compare cluster assignments across different samples. Higher values indicate more consistent customer groups.
- Minimum cluster share measures the size of the smallest cluster. It helps identify solutions that create very small customer groups.

The search prefers configurations with stability of at least 0.75 and a minimum cluster share of at least 5%.

If no configuration meets both conditions, the search uses less strict conditions. These thresholds are practical rules for model selection, not statistical significance tests.

## 5. Reference Silhouette

Different feature sets and preprocessing methods produce different distance spaces. This makes their original Silhouette Scores difficult to compare directly.

We calculate an additional Silhouette Score using a fixed reference space containing 47 numerical features processed with log transformation, clipping and standard scaling.

The model is still trained using its own feature set. Only the evaluation of its cluster labels is performed in the reference space.

Reference Silhouette provides a common basis for comparison. However, the reference space can also contain redundant features, so this score should be considered together with stability, cluster size and business meaning.

## 6. Model comparison

We test 11 input and preprocessing configurations with both K-Means and E-Means. Each configuration is evaluated with K from 2 to 12.

This gives 121 configurations for each algorithm and 242 clustering configurations in total.

The table shows the selected K for each configuration and algorithm.

| Feature set | Processing | K-Means K | Silhouette | E-Means K | Silhouette |
|---|---|---:|---:|---:|---:|
| Kaggle | Log and clip | 5 | 0.1668 | 5 | 0.1643 |
| Behavior | Log and clip | 2 | 0.2784 | 2 | 0.2784 |
| Merged | Log and clip | 2 | 0.1917 | 2 | 0.1909 |
| Selected | Log and clip | 3 | 0.1352 | 3 | 0.1352 |
| Selected | Standard | 2 | 0.4055 | 3 | 0.1376 |
| Selected | Robust | 2 | 0.7892 | 2 | 0.3541 |
| Selected PCA 90% | Log and clip | 3 | 0.1461 | 3 | 0.1461 |
| Full numeric | Log and clip | 3 | 0.1231 | 4 | 0.1149 |
| Full numeric PCA 90% | Log and clip | 3 | 0.1339 | 4 | 0.1256 |
| Full numeric PCA 95% | Log and clip | 3 | 0.1290 | 4 | 0.1209 |
| Full filtered | Log and clip | 3 | 0.1173 | 3 | 0.1173 |

K-Means and E-Means produce similar results for several feature sets. However, their results differ when using StandardScaler and RobustScaler.

K-Means with RobustScaler achieves the highest original Silhouette Score of 0.7892. Its smallest cluster contains only 2.72% of customers, which is below the preferred minimum cluster share.

E-Means with RobustScaler achieves a Silhouette Score of 0.3541 and stability of 0.9983. Its smallest cluster contains 16.88% of customers, but its Reference Silhouette is only 0.0527.

## 7. Feature selection and PCA ablation

We also test Principal Component Analysis (PCA) to study whether reducing the number of dimensions can improve clustering.

PCA combines the original features into new components. We test components that retain at least 90% or 95% of the variance.

The following comparison uses K-Means with the same preprocessing method and K = 3.

| Feature set | Dimensions | Silhouette | Reference Silhouette | Stability |
|---|---:|---:|---:|---:|
| Full numeric | 47 | 0.1231 | 0.1231 | 0.9841 |
| Full filtered | 33 | 0.1173 | 0.1157 | 0.9807 |
| Selected | 20 | 0.1352 | 0.1054 | 0.9950 |
| Full PCA 90% | 20 | 0.1339 | 0.1226 | 0.8147 |
| Full PCA 95% | 24 | 0.1290 | 0.1231 | 0.9769 |
| Selected PCA 90% | 13 | 0.1461 | 0.1069 | 0.9919 |

PCA with 95% retained variance reduces the full numerical input from 47 to 24 dimensions while maintaining a similar Reference Silhouette and high stability.

The selected feature set with PCA produces a higher original Silhouette Score than the selected feature set without PCA. However, its Reference Silhouette remains lower than that of the full numerical features.

These results show that dimensionality reduction can be useful, but it does not consistently improve all evaluation metrics. The original features are also easier to explain when describing customer groups.

## 8. Selected clustering configuration

The model selection process compares the selected configurations using Reference Silhouette and stability while considering the minimum cluster share.

The selected configuration is K-Means with 20 business features, StandardScaler and K = 2.

| Metric | Result |
|---|---:|
| Number of clusters | 2 |
| Silhouette Score | 0.4055 |
| Reference Silhouette | 0.3064 |
| Davies-Bouldin Index | 1.1298 |
| Calinski-Harabasz Index | 1576.9908 |
| Mean Squared Error | 17.2752 |
| Stability (ARI) | 0.9995 |
| Minimum cluster share | 5.38% |

This configuration provides more stable and better separated customer groups in the reference space than the eligible alternatives.

However, the selected value of K should be treated as a practical choice based on the tested configurations. The results do not establish that two natural customer groups are statistically proven to exist.

## 9. Customer profiles

The selected model divides the 10,000 customers into two groups.

| Feature | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Customers | 538 | 9,462 |
| Share | 5.38% | 94.62% |
| Recency (days) | 167.93 | 5.78 |
| Monthly transactions | 4.62 | 13.02 |
| Monthly transaction amount | 828.64 | 2170.09 |
| Monthly app logins | 4.77 | 17.53 |
| Mobile transaction share | 59.86% | 65.36% |
| Transaction trend | -0.2432 | -0.0116 |
| Login trend | -0.2119 | -0.0114 |
| Monthly complaints | 0.0587 | 0.0634 |
| Failed transaction rate | 1.56% | 1.33% |
| Average payment | 182.28 | 172.39 |
| Transaction variation | 1.0650 | 0.3227 |
| Credit score | 644.79 | 650.85 |
| Balance | 79191.09 | 76332.07 |
| Average age | 39.88 | 38.87 |
| Active members | 0.00% | 54.44% |
| Churn rate | 44.05% | 19.02% |

Cluster 0 contains customers with low banking activity. Their last transaction was about 168 days ago on average. They make fewer transactions, use the mobile app less often and have declining activity.

Their churn rate is 44.05%, compared with 19.02% in Cluster 1. The bank could consider this group for customer reactivation and retention campaigns.

Cluster 1 contains most customers. They use banking services more frequently and have a lower churn rate.

The main limitation is the difference in cluster sizes. The selected model identifies a small group of inactive customers, but it provides limited detail about different customer types within the larger group.

## 10. Results and execution

The results suggest that customer behavior helps identify inactive customers with a higher churn rate.

K-Means is selected under the current evaluation rules. E-Means remains useful for comparison, particularly when different preprocessing methods are used.

The full results are saved in `results_clustering.json`, including the search results, fixed-K comparisons and customer profiles.

To run the pipeline, execute `feature_selection.ipynb`, run `main.py`, and then open `ablation_study.ipynb`.

![Clustering metrics](clustering_metrics.png)

![Customer clusters](clusters.png)
