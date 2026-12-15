# Customer Segmentation

**Previous run:** Numerical findings below are from the earlier V3 run. Generated output files have been removed. Run the notebooks and scripts to obtain fresh results.


## 1. Model choice and feature selection

K-Means groups customers by assigning each customer to the nearest cluster center and updating the centers to reduce the within-cluster squared distance. It is simple, fast and easy to explain. This makes it a useful baseline for customer segmentation. We also implement E-Means as a second clustering method, but its results are not available in this version because the required FAISS E-Means module could not be run in the experiment environment.

For clustering, we select features based on customer behavior and business meaning without using the churn label. The first set contains seven Kaggle profile features. A second set contains 15 behavioral features covering transaction frequency, transaction value, app engagement, channel use, trends and complaints. Combining these with profile features and two additional customer measures gives 24 business features. Correlation filtering reduces these 24 features to 20. We also test all 47 eligible numerical features and a filtered set of 33 features. Non-numerical columns, customer ID, target and RFM scores are excluded from the full numerical set.

| Removed from 24-feature set | Kept feature | Absolute correlation |
| --- | --- | --- |
| Balance trend | Net cash flow | 0.9265 |
| Last-three-month transaction ratio | Transaction trend | 0.8792 |
| Last-three-month login ratio | Login trend | 0.8797 |
| Estimated salary | Average payment | 0.9743 |

The filter keeps the first business representative in the ordered list when two numerical features have an absolute Spearman correlation above 0.85. This is an unsupervised rule. It does not use churn to choose the features. For the full numerical set, the same rule removes 14 features, leaving 33.

The 20 selected inputs include recency, average monthly transactions, average monthly transaction amount, average monthly logins, mobile transaction share, transaction and login trends, average monthly complaints, failed transaction rate, average payment, transaction variation, net cash flow, credit score, tenure, balance, product count, credit card ownership, active member status, age and balance-to-income ratio.

## 2. Preprocessing and PCA

We compare three preprocessing methods. Standard scaling fills missing numerical values with the median and standardizes the variables. Log clipping first applies log(1 + x) to nonnegative features with skewness above 2, clips non-binary numerical features to the 1st and 99th percentiles, fills missing values with the median and applies StandardScaler. Robust scaling uses the same log and clipping steps but uses RobustScaler, which scales data using the median and interquartile range. Clipping limits extreme values without deleting customers.

We also test Principal Component Analysis (PCA). PCA combines the original variables into new components that capture much of the variation in the data. It does not remove individual original features in the same way as correlation filtering. We test retaining at least 90% or 95% of the variance after numerical preprocessing. This helps us check whether fewer dimensions can preserve the structure of customer groups. However, PCA components are harder to explain in business terms, so a smaller input size alone is not enough to choose PCA.

## 3. The initial problem with the elbow method

In the earlier version of the project, we used the elbow method to find a suitable number of clusters. The method plots the within-cluster mean squared distance against the number of clusters, K. Normally, the error decreases as K increases. An elbow is a point where adding more clusters gives much less improvement. However, the earlier dataset did not show a clear and consistent elbow across preprocessing methods. A numerical elbow heuristic suggested K = 6 for baseline, standard and log-clipped inputs, but K = 4 for robust-scaled inputs. The log-clipped solution selected by the other metrics was K = 2, not K = 6.

| Earlier preprocessing | Suggested elbow K | Elbow strength | K selected by metrics |
| --- | --- | --- | --- |
| Kaggle baseline | 6 | 0.1866 | 7 |
| Standard | 6 | 0.2016 | 2 |
| Log clipping | 6 | 0.2056 | 2 |
| Robust | 4 | 0.2417 | 2 |

The elbow strength above is the distance-based heuristic saved by the earlier code, not a p-value or a formal statistical significance measure. Thus, it is more accurate to say that the elbow was unclear as a decision rule, rather than that no elbow existed. Customers may form a continuous range of engagement instead of several perfectly separated groups. Overlapping behavior, correlated variables, high dimensionality and different feature scales can all make the elbow less clear. The old log-clipped K-Means result had a Silhouette Score of 0.2106, a Davies-Bouldin Index of 1.7575 and stability of 0.9941. This showed that the groups were stable but still overlapped.

We therefore do not force K to match the elbow. In the updated version, we search K = 2 to 12 for each configuration. We use five K-Means initializations and a fixed random seed. The search covers 11 preprocessing/feature configurations, giving 121 evaluated K-Means configurations. To reduce the risk of selecting very small or unstable groups, we prefer solutions with a minimum cluster share of 5% and stability of at least 0.75. Within each configuration, we select the highest native Silhouette among eligible K values. If no K passes both rules, we first relax the stability rule and then the size rule. These thresholds are practical project choices, not universal standards.

## 4. Evaluation metrics and why we use them

We use several metrics because no single metric fully describes the quality of a clustering result.

- **Mean Squared Error (MSE):** The average squared distance between customers and their assigned cluster centers. Lower values mean that points are closer to their centers. It is useful for the elbow method, but it usually decreases as K increases. It also depends on the scale and number of input dimensions.
- **Silhouette Score:** Compares the average distance to customers in the same cluster with the average distance to the nearest other cluster. It ranges from -1 to 1; higher values mean better separation. Values near zero suggest overlapping groups. We calculate it using a fixed sample of up to 800 customers to reduce computation time.
- **Davies-Bouldin Index (DBI):** Compares the spread within clusters with the distance between their centers. A lower value means more compact and better separated clusters. It provides a second view of cluster quality.
- **Calinski-Harabasz Index (CHI):** Compares separation between clusters with spread within clusters, adjusted for the number of clusters and samples. A higher value is generally preferred. It is useful as supporting evidence, but depends on the feature space and scale.
- **Stability (Adjusted Rand Index, ARI):** Measures whether the same customers stay together when the model is trained again on different samples. We refit on two random 80% subsamples of the already preprocessed data and compare assignments for all customers with the original partition. An ARI close to 1 indicates similar groups. High stability does not prove that a group is useful for business, and this experiment does not measure changes in preprocessing itself.
- **Minimum cluster share:** The percentage of customers in the smallest cluster. It helps us avoid selecting very small groups only because they improve an internal metric. A small group may still be useful if it represents an important customer segment.

We also use a reference Silhouette Score to compare feature sets. A normal Silhouette Score is calculated in the same space used to train the model. If one model uses 47 features and another uses 13 PCA components, their distance spaces are different. To add a common comparison, we calculate Silhouette again using each model's cluster labels in the same 47-dimensional log-clipped and standardized numerical reference space. No model is retrained for this calculation. A higher reference score means the labels are better separated in that reference space. However, the full feature set contains correlated variables and can give repeated information extra weight. The reference score is therefore a supporting metric, not proof that one segmentation is the best.

## 5. Ablation study: full, filtered and selected features

An ablation study helps us measure how the results change when we remove or transform inputs while keeping the main algorithm and evaluation rules the same. The following table shows the best K chosen within each of the 11 K-Means configurations. 'Log' means log clipping followed by standard scaling. 'Ref.' is the reference Silhouette, and 'Min.' is the smallest cluster share.

| Input set | Scale | Dims | K | Sil. | Ref. | DBI | ARI | Min. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kaggle | Log | 7 | 5 | 0.1668 | 0.0270 | 2.0355 | 0.7641 | 12.77% |
| Behavior | Log | 15 | 2 | 0.2784 | 0.1467 | 1.6391 | 0.9841 | 26.34% |
| Merged | Log | 24 | 2 | 0.1917 | 0.1510 | 2.1575 | 0.9903 | 25.75% |
| Selected | Log | 20 | 3 | 0.1352 | 0.1054 | 2.1791 | 0.9950 | 5.97% |
| Selected | Std | 20 | 2 | 0.4055 | 0.3064 | 1.1298 | 0.9995 | 5.38% |
| Selected | Robust | 20 | 2 | 0.7892 | 0.3796 | 0.3353 | 0.9980 | 2.72% |
| Selected PCA 90% | Log | 13 | 3 | 0.1461 | 0.1069 | 2.0724 | 0.9919 | 5.97% |
| Full numeric | Log | 47 | 3 | 0.1231 | 0.1231 | 2.2509 | 0.9841 | 5.85% |
| Full PCA 90% | Log | 20 | 3 | 0.1339 | 0.1226 | 2.1289 | 0.8147 | 5.89% |
| Full PCA 95% | Log | 24 | 3 | 0.1290 | 0.1231 | 2.1793 | 0.9775 | 5.87% |
| Full filtered | Log | 33 | 3 | 0.1173 | 0.1157 | 2.3702 | 0.9807 | 5.81% |

The corresponding MSE and Calinski-Harabasz values are given below. These metrics should mainly be compared within the same input space, because different scaling methods and dimensions change the distances.

| Input set | Scale | K | MSE | CHI |
| --- | --- | --- | --- | --- |
| Kaggle | Log | 5 | 4.5275 | 1364.56 |
| Behavior | Log | 2 | 11.6307 | 2896.34 |
| Merged | Log | 2 | 20.5656 | 1669.62 |
| Selected | Log | 3 | 15.5842 | 1416.33 |
| Selected | Std | 2 | 17.2752 | 1576.99 |
| Selected | Robust | 2 | 21.5110 | 9725.47 |
| Selected PCA 90% | Log | 3 | 14.0331 | 1566.06 |
| Full numeric | Log | 3 | 37.9731 | 1188.23 |
| Full PCA 90% | Log | 3 | 33.8572 | 1324.79 |
| Full PCA 95% | Log | 3 | 35.6577 | 1261.19 |
| Full filtered | Log | 3 | 26.7045 | 1178.38 |

The Kaggle-only baseline reaches a Silhouette of 0.1668 with K = 5 and stability of 0.7641. Behavioral features alone give a higher native Silhouette of 0.2784 with K = 2 and stability of 0.9841. The minimum cluster share is 26.34%, so the groups are relatively large. Adding all 24 business features reduces native Silhouette to 0.1917, even though the reference Silhouette increases slightly from 0.1467 to 0.1510. These results suggest that behavior is useful for separating customers, but adding more information does not always improve separation in the training space.

The 47 full numerical features give a native Silhouette of 0.1231 at K = 3. Filtering them to 33 gives 0.1173, while the 20 selected business features with log clipping give 0.1352. To separate the effect of feature selection from the effect of K, we also compare the configurations at a fixed K = 3. All rows below use log clipping and standard scaling.

| Input set | Dims | Sil. | Ref. | DBI | ARI | Min. |
| --- | --- | --- | --- | --- | --- | --- |
| Kaggle | 7 | 0.1618 | 0.0302 | 2.0689 | 0.5930 | 29.45% |
| Behavior | 15 | 0.2111 | 0.1001 | 1.6599 | 0.9965 | 5.72% |
| Merged | 24 | 0.1063 | 0.0863 | 2.5010 | 0.9821 | 19.27% |
| Selected | 20 | 0.1352 | 0.1054 | 2.1791 | 0.9950 | 5.97% |
| Selected PCA 90% | 13 | 0.1461 | 0.1069 | 2.0724 | 0.9919 | 5.97% |
| Full numeric | 47 | 0.1231 | 0.1231 | 2.2509 | 0.9841 | 5.85% |
| Full PCA 90% | 20 | 0.1339 | 0.1226 | 2.1289 | 0.8147 | 5.89% |
| Full PCA 95% | 24 | 0.1290 | 0.1231 | 2.1793 | 0.9775 | 5.87% |
| Full filtered | 33 | 0.1173 | 0.1157 | 2.3702 | 0.9807 | 5.81% |

## 6. PCA results for clustering

PCA on the 47 numerical features reduces the input to 20 components at the 90% target (91.13% variance retained) or 24 components at the 95% target (95.01% retained). PCA on the 20 selected business features reduces the input to 13 components (92.15% retained). At K = 3, full PCA at 90% improves native Silhouette from 0.1231 to 0.1339, but reduces stability from 0.9841 to 0.8147. Full PCA at 95% gives a native Silhouette of 0.1290 and a reference Silhouette of 0.1231, nearly the same reference score as the full input, with stability of 0.9775. This reduces the dimension count by 48.94% (47 to 24) while keeping much of the measured structure.

Selected PCA at 90% increases native Silhouette from 0.1352 to 0.1461, but its reference Silhouette is only 0.1069. These findings show that PCA can reduce input size, especially at the 95% target, but the improvement in native separation does not always carry over to the reference space. PCA is worth keeping as a comparison rather than automatically choosing it for the final customer segments.

## 7. Selection of the current K-Means solution

The highest native Silhouette in the study is 0.7892 for the 20 selected features with robust scaling and K = 2. Its DBI is also very low (0.3353), and stability is 0.9980. However, the smallest cluster contains only 2.72% of customers. This does not meet our 5% preferred minimum size. It may be isolating a small, unusual group instead of creating useful segments for the wider customer base. We therefore do not choose this solution at this stage.

Among the non-Kaggle solutions that pass the size and stability rules, the current code chooses the highest reference Silhouette, using stability as a secondary rule. It selects K-Means with 20 selected features, standard scaling and K = 2. The native Silhouette is 0.4055, reference Silhouette is 0.3064, DBI is 1.1298, CHI is 1,576.99, MSE is 17.2752 and stability is 0.9995. The smallest cluster share is 5.38%. This is the current candidate, not a final decision before E-Means and business review.

The K search for this configuration shows why we do not rely on MSE alone. MSE continues to fall from 17.2752 at K = 2 to 11.0606 at K = 12, but native and reference Silhouette generally fall sharply after K = 2. More clusters do not necessarily produce better customer groups.

| K | MSE | Sil. | Ref. | ARI | Min. |
| --- | --- | --- | --- | --- | --- |
| 2 | 17.2752 | 0.4055 | 0.3064 | 0.9995 | 5.38% |
| 3 | 15.2926 | 0.1379 | 0.1036 | 0.9881 | 5.03% |
| 4 | 14.3701 | 0.1325 | 0.0866 | 0.9937 | 5.00% |
| 5 | 13.7339 | 0.1222 | 0.0807 | 0.9619 | 4.99% |
| 6 | 13.2080 | 0.1123 | 0.0767 | 0.7771 | 4.97% |
| 7 | 12.7663 | 0.0978 | 0.0645 | 0.6958 | 4.89% |
| 8 | 12.0923 | 0.1039 | 0.0698 | 0.9548 | 2.62% |
| 9 | 11.8232 | 0.1009 | 0.0646 | 0.6027 | 2.64% |
| 10 | 11.5343 | 0.0938 | 0.0542 | 0.6111 | 2.62% |
| 11 | 11.2549 | 0.0958 | 0.0584 | 0.7264 | 2.63% |
| 12 | 11.0606 | 0.0953 | 0.0520 | 0.8073 | 2.60% |

## 8. Customer profiles and business interpretation

The current K-Means model produces a small group of 538 customers and a large group of 9,462 customers. To understand what these groups mean, we compare their original average values and calculate churn rates after training. The names below are suggested business labels based on the observed profiles, not labels supplied to the model.

| Measure | Cluster 0: Low engagement | Cluster 1: Other customers |
| --- | --- | --- |
| Customers | 538 | 9,462 |
| Customer share | 5.38% | 94.62% |
| Churn rate | 44.05% | 19.02% |
| Recency (days) | 167.93 | 5.78 |
| Monthly transactions | 4.62 | 13.02 |
| Monthly transaction amount | 828.64 | 2,170.09 |
| Monthly logins | 4.77 | 17.53 |
| Mobile transaction share | 59.86% | 65.36% |
| Transaction trend | -0.2432 | -0.0116 |
| Login trend | -0.2119 | -0.0114 |
| Monthly complaints | 0.0587 | 0.0634 |
| Failed transaction rate | 1.56% | 1.33% |
| Average payment | 182.28 | 172.39 |
| Transaction variation (CV) | 1.0650 | 0.3227 |
| Annual net cash flow | 126.12 | -175.49 |
| Credit score | 644.79 | 650.85 |
| Tenure (years) | 5.08 | 5.01 |
| Balance | 79,191.09 | 76,332.07 |
| Number of products | 1.49 | 1.53 |
| Credit card ownership | 73.05% | 70.41% |
| Active member share | 0.00% | 54.44% |
| Age | 39.88 | 38.87 |
| Balance-to-income ratio | 1.5132 | 1.4148 |
| Estimated salary | 104,868.84 | 99,818.53 |

Cluster 0 has much lower engagement. Its customers have not made a transaction for about 168 days on average, compared with 5.78 days in Cluster 1. They make about 4.62 transactions and 4.77 app logins per month, compared with 13.02 transactions and 17.53 logins in Cluster 1. None of the customers in Cluster 0 are marked as active members. The churn rate is 44.05%, compared with 19.02% for Cluster 1. This difference of about 25 percentage points suggests that the small group may be useful for targeted retention campaigns. Its average balance is still relatively high, so low transaction activity does not necessarily mean a customer has no value to the bank.

Cluster 1 contains 94.62% of customers. This broad group should not be treated as uniformly low risk because its churn rate is still 19.02%. The uneven sizes are a limitation for a general segmentation task. We should compare E-Means and other eligible K-Means solutions before deciding whether the project needs more detailed customer groups. For example, the behavior-only K = 2 solution has a larger minimum share of 26.34%, though lower reference Silhouette. The current candidate is better described as identifying a small low-engagement group than as a complete segmentation of all customer types.

## 9. E-Means comparison (to be completed)

E-Means is implemented in the code but was skipped in the current run because the required FAISS module was not available. No performance values are reported for E-Means. After running it, we will compare it with K-Means using the same feature sets, preprocessing methods, K range, evaluation sample and stability rules. We will report the best K, all main clustering metrics and cluster profiles before making the final choice.

| Model | Features / scaling | K | Sil. | Ref. | DBI | ARI | Min. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K-Means | 20 / Standard | 2 | 0.4055 | 0.3064 | 1.1298 | 0.9995 | 5.38% |
| E-Means | To be completed | — | — | — | — | — | — |

## Files and reproducibility

- [feature_selection.ipynb](feature_selection.ipynb): analysis and selection without churn labels.
- `selected_features.json` (generated): feature sets used for training.
- [ablation_study.ipynb](ablation_study.ipynb): saved comparison tables and plots.
- `results_clustering.json` (generated): all 121 K-Means search rows, fixed-K comparisons for K = 2, 3 and 5, and customer profiles.

Run `python models/clustering/main.py` from the project root.

## Saved figures

Generated after training: `clustering_metrics.png`.

Generated after training: `clusters.png`.
