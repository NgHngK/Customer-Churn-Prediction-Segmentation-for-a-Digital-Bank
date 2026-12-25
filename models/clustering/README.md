# Customer Segmentation

The results below are from the completed experiments on the supplied dataset. Generated files are not included in this package. Run the notebooks and scripts to reproduce the results and create checkpoints.

## Feature selection and preprocessing

We compare K-Means and E-Means to group customers with similar banking behavior. We use customer profile and behavior features without using the churn label. The churn label is only used to describe the resulting groups.

We test seven Kaggle features, 15 behavior features, a compact set of 13 behavior features, 24 merged features, 20 selected features, 47 numerical features and 33 filtered numerical features. We use an absolute Spearman correlation threshold of 0.85 to check redundant features.

Features have different ranges and distributions. We compare median imputation and StandardScaler, log transformation and percentile clipping with StandardScaler, and log transformation and clipping with RobustScaler. We also test PCA with 90% and 95% retained variance.

## Model comparison

We test K from 2 to 12 for 12 input and preprocessing configurations with both algorithms, giving 264 experiments. We compare Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, mean squared distance, stability and minimum cluster share. Reference Silhouette evaluates the labels in the same 47-feature reference space. The search prefers stability of at least 0.75 and a minimum cluster share of 5%. These are practical selection rules, not statistical significance tests.

The table reports the selected K for each configuration.

| Dataset | Processing | Model | K | Silhouette | Reference | Stability | Min. share |
| --- | --- | --- | --- | --- | --- | --- | --- |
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

K-Means gives the same results on every run. A few E-Means results changed between faiss installations, so E-Means is only a comparison.

## PCA and feature selection

The following comparison uses K-Means at K = 3 with log transformation, clipping and standard scaling.

| Dataset | Dimensions | Silhouette | Reference | Stability |
| --- | --- | --- | --- | --- |
| Kaggle | 7 | 0.1618 | 0.0302 | 0.9872 |
| Behavior | 15 | 0.2111 | 0.1001 | 0.9965 |
| Merged | 24 | 0.1063 | 0.0863 | 0.9821 |
| Selected | 20 | 0.1352 | 0.1054 | 0.9950 |
| Selected PCA 90% | 13 | 0.1461 | 0.1069 | 0.9919 |
| Full numeric | 47 | 0.1231 | 0.1231 | 0.9841 |
| Full numeric PCA 90% | 20 | 0.1339 | 0.1226 | 0.8147 |
| Full numeric PCA 95% | 24 | 0.1290 | 0.1231 | 0.9769 |
| Full filtered | 33 | 0.1173 | 0.1157 | 0.9807 |

PCA reduces input dimensions but does not consistently improve the metrics. Original features are also easier to explain when describing customer groups.

## Selected model and customer profiles

The highest silhouette overall is 0.79 (K = 2, 20 selected features, robust scaling), but its smaller group holds only 2.7% of customers, below the 5% minimum. Among solutions that meet the minimum, the highest is K = 2 on the same features with standard scaling (0.41). We do not use it either: it puts 95% of customers in one group, and the rule "no transaction for more than 60 days" gives the same labels for 99.4% of customers.

The final model is K-Means on the compact behavior set. This set removes three features that repeat others (Spearman above 0.85) and adds the Q4 / Q3 transaction ratio, so every input is available in the API. We refit each K on 20 samples of 80% of customers and take the largest K with average stability of at least 0.95 and no group below 5%.

| K | Silhouette | Stability (average) | Stability (lowest) | Smallest group |
| --- | --- | --- | --- | --- |
| 2 | 0.396 | 0.922 | 0.635 | 7.6% |
| 3 | 0.166 | 0.979 | 0.957 | 6.3% |
| 4 | 0.145 | 0.971 | 0.931 | 5.6% |
| 5 | 0.139 | 0.820 | 0.574 | 5.6% |
| 6 | 0.137 | 0.839 | 0.706 | 5.4% |
| 7 | 0.144 | 0.784 | 0.501 | 2.6% |
| 8 | 0.135 | 0.813 | 0.569 | 2.6% |

K = 4 is selected. Churn was not used to build the groups and is shown only to describe them.

| Segment | Customers | Churn | Transactions / month | Logins / month | Days since last transaction | Transaction trend / month |
| --- | --- | --- | --- | --- | --- | --- |
| Engaged Core | 2,782 | 12.1% | 20.1 | 27.0 | 4 | +0.4% |
| Light-use | 4,034 | 15.2% | 10.6 | 14.3 | 4 | +0.9% |
| Declining | 2,620 | 32.0% | 9.4 | 12.6 | 9 | -5.8% |
| Dormant | 564 | 43.8% | 4.7 | 4.9 | 163 | -23.8% |

A silhouette of 0.15 is low: the groups overlap and are useful divisions of a continuous population, not natural clusters.

## How to run

Run `feature_selection.ipynb`, then `python models/clustering/main.py` from the project root. Open `ablation_study.ipynb` after training. The script generates `results_clustering.json`, `clustering_metrics.png` and `clusters.png`.


## Model checkpoints


Each algorithm, input configuration, preprocessing method and K has its own checkpoint in `checkpoints/<algorithm>/<dataset_method>/k_XX.joblib`. The file contains centroids, training labels, the original feature list, fitted preprocessing, optional PCA and evaluation metrics. Running `main.py` again skips completed K values. `best_model.joblib` follows the rule above. Use `../inference.py` to assign new customers to saved centroids; see the [model README](../README.md) for commands.
