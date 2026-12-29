# Customer segmentation

We compare K-Means and E-Means to group customers with similar banking behavior. K-Means updates centroids after a full pass over the data. E-Means uses smaller batches and an exponential moving average to update centroids. The implementation uses `faiss.contrib.e_means.NumpyEmeans` with five epochs. Speed is not a deciding factor for 10,000 customers.

Clustering fits all customers without using churn as an input. Churn rates are used after fitting to describe the segments. However, the generated behavioral features partly depend on the original churn label, so differences between segments must be interpreted within the simulation.

## Feature sets and preprocessing

| Feature set | Features | Description |
| --- | ---: | --- |
| Kaggle | 7 | Numeric original profile features |
| Behavior | 15 | Behavioral features |
| Behavior compact | 13 | Reduced behavior set with the Q4/Q3 transaction ratio |
| Merged | 24 | Profile and behavioral features |
| Selected | 20 | Merged set after correlation filtering |
| Full numeric | 47 | All eligible numeric predictors |
| Full filtered | 33 | Full numeric set after correlation filtering |

The filter removes constants and keeps the first feature in pairs with absolute Spearman correlation above 0.85. The compact behavior set removes `balance_trend_slope_12m`, `tx_last3_vs_before` and `login_last3_vs_before` from the 15-feature set and adds `tx_q4_vs_q3_ratio`. It avoids redundant signals and uses features available in the API. The final inputs describe behavior rather than demographics. See [selected_features.json](selected_features.json) for all feature names.

The [feature analysis notebook](../feature_analysis/analyze_features.ipynb) identifies missing values, skewed distributions and strongly correlated variables. Redundant features can give the same behavioral signal too much weight in distance-based clustering. Extreme values can also affect centroid positions. These findings motivate the comparison of feature filtering, log transformation, percentile clipping and scaling methods.

We compare three preprocessing methods: `standard` (median imputation and StandardScaler), `log_clip` (log transform nonnegative features with skewness above 2, clip at the 1st and 99th percentiles, median imputation and StandardScaler), and `robust` (the same transformations with RobustScaler). PCA with 90% or 95% retained variance is also tested.

## Initial search

We test 12 input and preprocessing configurations, two algorithms and K from 2 to 12, giving 264 experiments. The metrics are Silhouette, Davies-Bouldin, Calinski-Harabasz, mean squared distance to centroids, stability and minimum cluster share. Silhouette uses a sample of 800 customers. Reference Silhouette measures the same labels in the common 47-feature space after log transformation, clipping and scaling. Stability is the mean Adjusted Rand Index (ARI) between the full-data labels and assignments from two refits on 80% subsamples.

For each configuration, we choose the highest Silhouette among solutions with stability of at least 0.75 and a smallest cluster of at least 5%. If none qualify, we drop the stability condition. If no solution meets the size condition, we choose the highest Silhouette without either condition. These are practical rules, not significance tests.

| Dataset | Processing | Model | K | Silhouette | Reference | Stability | Min. share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Kaggle | log_clip | K-Means | 5 | 0.1668 | 0.0270 | 0.7641 | 12.77% |
| Kaggle | log_clip | E-Means | 5 | 0.1643 | 0.0206 | 0.3468 | 15.09% |
| Behavior | log_clip | K-Means | 2 | 0.2784 | 0.1467 | 0.9841 | 26.34% |
| Behavior | log_clip | E-Means | 2 | 0.2784 | 0.1467 | 0.9849 | 26.61% |
| Behavior compact | log_clip | K-Means | 2 | 0.3957 | 0.2614 | 0.9326 | 7.65% |
| Behavior compact | log_clip | E-Means | 2 | 0.3850 | 0.2517 | 0.9675 | 8.04% |
| Merged | log_clip | K-Means | 2 | 0.1917 | 0.1510 | 0.9903 | 25.75% |
| Merged | log_clip | E-Means | 2 | 0.1909 | 0.1503 | 0.9854 | 25.79% |
| Selected | log_clip | K-Means | 3 | 0.1352 | 0.1054 | 0.9950 | 5.97% |
| Selected | log_clip | E-Means | 3 | 0.1352 | 0.1054 | 0.9937 | 5.97% |
| Selected | standard | K-Means | 2 | 0.4055 | 0.3064 | 0.9995 | 5.38% |
| Selected | standard | E-Means | 3 | 0.1376 | 0.1041 | 0.9910 | 5.05% |
| Selected | robust | K-Means | 2 | 0.7892 | 0.3796 | 0.9980 | 2.72% |
| Selected | robust | E-Means | 2 | 0.7892 | 0.3796 | 0.4804 | 2.72% |
| Selected PCA 90% | log_clip | K-Means | 3 | 0.1461 | 0.1069 | 0.9919 | 5.97% |
| Selected PCA 90% | log_clip | E-Means | 3 | 0.1461 | 0.1073 | 0.9918 | 5.96% |
| Full numeric | log_clip | K-Means | 3 | 0.1231 | 0.1231 | 0.9841 | 5.85% |
| Full numeric | log_clip | E-Means | 4 | 0.1149 | 0.1149 | 0.4096 | 5.83% |
| Full numeric PCA 90% | log_clip | K-Means | 3 | 0.1339 | 0.1226 | 0.8147 | 5.89% |
| Full numeric PCA 90% | log_clip | E-Means | 4 | 0.1256 | 0.1149 | 0.4137 | 5.87% |
| Full numeric PCA 95% | log_clip | K-Means | 3 | 0.1290 | 0.1231 | 0.9769 | 5.87% |
| Full numeric PCA 95% | log_clip | E-Means | 4 | 0.1209 | 0.1150 | 0.4137 | 5.86% |
| Full filtered | log_clip | K-Means | 3 | 0.1173 | 0.1157 | 0.9807 | 5.81% |
| Full filtered | log_clip | E-Means | 3 | 0.1173 | 0.1157 | 0.9850 | 5.81% |

E-Means does not consistently improve on K-Means, and some results vary between FAISS installations. If its implementation is unavailable, the search can skip E-Means. The 264 results and other metrics are in [results_clustering.json](results_clustering.json).

## Feature and PCA comparison

This table compares K-Means at a fixed K of 3 using log_clip preprocessing. It separates the effect of feature selection from changes in K.

| Dataset | Dimensions | Silhouette | Reference | Stability |
| --- | ---: | ---: | ---: | ---: |
| Kaggle | 7 | 0.1618 | 0.0302 | 0.9872 |
| Behavior | 15 | 0.2111 | 0.1001 | 0.9965 |
| Merged | 24 | 0.1063 | 0.0863 | 0.9821 |
| Selected | 20 | 0.1352 | 0.1054 | 0.9950 |
| Selected PCA 90% | 13 | 0.1461 | 0.1069 | 0.9919 |
| Full numeric | 47 | 0.1231 | 0.1231 | 0.9841 |
| Full numeric PCA 90% | 20 | 0.1339 | 0.1226 | 0.8147 |
| Full numeric PCA 95% | 24 | 0.1290 | 0.1231 | 0.9769 |
| Full filtered | 33 | 0.1173 | 0.1157 | 0.9807 |

PCA reduces dimensions but does not consistently improve separation or stability. Original features are also easier to interpret when describing customer groups.

## Final model selection

The highest Silhouette is 0.7892 for the 20-feature robust K-Means solution at K = 2, but its smaller group contains only 2.72% of customers. Standard scaling gives 0.4055 with a 5.38% smaller group, but 95% of customers belong to one group. A simple rule based on no transactions for over 60 days gives the same labels for 99.4% of customers. These solutions provide little detail for retention planning.

We therefore use K-Means on the 13-feature compact behavior set with log_clip preprocessing. We confirm K = 2 to 8 with 20 refits on 80% subsamples, keeping the full-data preprocessing fixed and comparing assignments on all customers. The final rule chooses the largest K with mean ARI of at least 0.95 and no group below 5%.

| K | Silhouette | Mean ARI | Lowest ARI | Smallest group |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0.396 | 0.922 | 0.635 | 7.6% |
| 3 | 0.166 | 0.979 | 0.957 | 6.3% |
| **4** | **0.145** | **0.971** | **0.931** | **5.6%** |
| 5 | 0.139 | 0.820 | 0.574 | 5.6% |
| 6 | 0.137 | 0.839 | 0.706 | 5.4% |
| 7 | 0.144 | 0.784 | 0.501 | 2.6% |
| 8 | 0.135 | 0.813 | 0.569 | 2.6% |

K = 3 and K = 4 meet both conditions. K = 4 is selected because it gives more detail while remaining stable. The selected model has Silhouette 0.1455, Reference Silhouette 0.0941, Davies-Bouldin 1.9539, Calinski-Harabasz 1885.3710, mean squared distance 8.3023, mean ARI 0.9713 and a minimum cluster share of 5.64%. The `selected` flag in the search rows refers to the initial search; `selected_model` records the final choice.

## Customer profiles

Segments are named after fitting using average behavior, not churn labels. The naming rules first check whether at least half of the cluster is dormant, then whether transaction trends are at or below -3% per month, then compare average transactions and logins with the portfolio averages. See [customer intelligence](../../customer_intelligence/README.md) for how the segments are used.

| Segment | Customers | Churn | Transactions/month | Logins/month | Recency (days) | Transaction trend/month |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engaged Core | 2,782 | 12.1% | 20.1 | 27.0 | 3.9 | +0.4% |
| Light-use | 4,034 | 15.2% | 10.6 | 14.3 | 4.5 | +0.9% |
| Declining | 2,620 | 32.0% | 9.4 | 12.6 | 9.2 | -5.8% |
| Dormant | 564 | 43.8% | 4.7 | 4.9 | 162.9 | -23.8% |

The low Silhouette shows that the groups overlap. They are stable divisions of a continuous customer population, not naturally separate customer types. The final report also shows that Declining customers account for about 40% of expected loss.

## How to run

Run [feature_selection.ipynb](feature_selection.ipynb) to rebuild the feature lists, then run from the project root:

```bash
python models/clustering/main.py
```

Open [ablation_study.ipynb](ablation_study.ipynb) to review the comparisons. The script writes `results_clustering.json`, `clustering_metrics.png` and `clusters.png`. Checkpoints are stored in `checkpoints/<algorithm>/<dataset_method>/k_XX.joblib`. The selected model is saved as `best_model.joblib`. See the [main README](../../README.md#inference) for checkpoint reuse and inference. The full method is described in Section 5 of the [final report](../../docs/Business%20Analytics-1.pdf).
