# Churn Prediction

**Previous run:** Numerical findings below are from the earlier V3 run. Generated output files have been removed. Run the notebooks and scripts to obtain fresh results.


## 1. Model choice and feature selection

We compare Logistic Regression, Random Forest and XGBoost. Logistic Regression is a simple baseline that estimates churn probability from the input features. Random Forest combines many decision trees to capture non-linear relationships and reduce the risk of relying on one tree. XGBoost builds trees step by step to correct earlier prediction errors. This comparison allows us to test both a simple linear model and more flexible tree-based models.

We start with all 52 eligible input features. Numerical correlation filtering is fitted on the 6,000-customer fitting subset. We use the same 0.85 absolute Spearman threshold and prioritize original Kaggle variables and important behavior variables. This removes 14 features and leaves 38. For example, annual transaction count and average monthly transaction count have a correlation of 0.9781; annual and average monthly complaint counts have a correlation of 0.9976. Unlike clustering, the classification feature list can use the churn label to find useful predictors.

Next, we train a Random Forest with 100 trees, minimum leaf size 2, balanced class weights and random seed 42. We use median imputation with missing indicators for numerical features and one-hot encoding for categorical features in this selection model. We measure permutation importance on the separate 2,000-customer inner validation set by shuffling each original feature twice and measuring the average decrease in ROC-AUC. If shuffling a feature reduces AUC, the model likely uses information from that feature. We keep features with a mean AUC decrease of at least 0.001, leaving 17 original features. The outer test set is not used to fit this selection step.

| Selected feature | Validation ROC-AUC decrease |
| --- | --- |
| product_group | 0.059947 |
| age | 0.027863 |
| country | 0.013082 |
| age_group | 0.007802 |
| balance | 0.006716 |
| avg_csat_score | 0.006687 |
| products_number | 0.005645 |
| avg_resolution_days | 0.004151 |
| balance_to_income | 0.004085 |
| inactive_50_plus | 0.003992 |
| failed_tx_rate | 0.003153 |
| gender | 0.002203 |
| atm_tx_12m | 0.002141 |
| avg_monthly_complaints | 0.001670 |
| net_cashflow_12m | 0.001651 |
| failed_tx_12m | 0.001571 |
| mobile_tx_share | 0.001142 |

Product group, age and country have the largest measured importance in this selection model. The final list also includes complaint experience, transaction failures, cash flow and transaction channels. Some derived variables, such as age group and product group, are retained together with the original variables. The numerical correlation rule does not test every categorical relationship. The importance scores depend on the fitted Random Forest and validation sample; they do not prove that a variable causes churn. Negative or small importance scores do not necessarily mean the feature is useless in every model.

## 2. Preprocessing and class imbalance

For final training, numerical features are filled with the median calculated on the training set. Missing indicators are added so the model can learn whether a value was missing. Nonnegative variables with training skewness above 2 are log-transformed, and numerical features are standardized. Categorical features are one-hot encoded, with unknown categories ignored when transforming the test set. All preprocessing steps are fitted using training data only. For PCA experiments, PCA is fitted after preprocessing; numerical values are standardized but one-hot columns keep their encoded scale.

The dataset is imbalanced: only about one in five customers has churned. A model that predicts every customer as non-churn would already reach 79.65% accuracy on the test set but would identify no churn customers. We use balanced sample weights for the three models so the minority class has a greater effect during training. We do not apply SMOTE in the final experiment pipeline. All eight feature configurations use the same fixed train/test split and model settings. Logistic Regression uses a maximum of 1,000 iterations; Random Forest uses 200 trees with minimum leaf size 2; XGBoost uses 180 trees, maximum depth 4 and a learning rate of 0.05.

## 3. Evaluation metrics and why we use them

The purpose of churn prediction is not only to classify customers correctly but also to help the bank decide which customers to contact. We therefore use several metrics rather than accuracy alone.

- **Accuracy:** The share of all customers classified correctly. It is easy to understand but can be misleading with an imbalanced dataset.
- **Balanced Accuracy:** The average of recall for churned and non-churned customers. It gives both classes equal importance.
- **Precision:** The share of predicted churn customers who actually churn. Higher precision reduces unnecessary retention contacts and helps control campaign costs.
- **Recall:** The share of actual churn customers identified by the model. Higher recall helps the bank miss fewer customers at risk of leaving.
- **F1-score:** The harmonic mean of precision and recall. It provides a useful balance when both missed churn customers and unnecessary contacts matter.
- **ROC-AUC:** Measures how well the model ranks churn customers above non-churn customers across decision thresholds. It is useful for comparing models without fixing a single threshold, but may hide differences in performance on the minority class.
- **PR-AUC:** The precision-recall summary reported by the code is average precision (AP). It focuses on the positive churn class across thresholds and is especially useful for imbalanced data. The random ranking baseline is close to the positive class share, 0.2035 on this test set.

We use ROC-AUC and PR-AUC as key ranking metrics and also compare F1, precision and recall at each model's default decision threshold. The final business threshold should be chosen using validation data and the cost of a missed churn customer versus the cost of an unnecessary retention offer. Accuracy alone should not decide the final model.

## 4. Ablation study design

We train all three models on eight input configurations, giving 24 model runs. The purpose is to measure the effect of adding generated and derived features, removing redundant features, selecting important features and using PCA. In the table, the original feature count is different from the number of input dimensions after encoding, missing indicators and PCA.

| Input set | Original features | Encoded dimensions | Model dimensions | Variance retained |
| --- | --- | --- | --- | --- |
| Kaggle | 10 | 13 | 13 | No PCA |
| Added features | 42 | 61 | 61 | No PCA |
| Merged | 52 | 74 | 74 | No PCA |
| Filtered | 38 | 56 | 56 | No PCA |
| Selected | 17 | 28 | 28 | No PCA |
| Merged PCA 90% | 52 | 74 | 22 | 90.53% |
| Merged PCA 95% | 52 | 74 | 29 | 95.22% |
| Selected PCA 90% | 17 | 28 | 13 | 91.01% |

## 5. Full model results

The following tables report all 24 results on the same 2,000-customer test set. LR stands for Logistic Regression, RF for Random Forest and XGB for XGBoost. BA is Balanced Accuracy and AP is the reported PR-AUC. All values are shown as proportions, rounded to four decimal places.

**Logistic Regression (LR)**

| Input set | Acc. | BA | Prec. | Recall | F1 | ROC-AUC | AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kaggle | 0.7135 | 0.7086 | 0.3872 | 0.7002 | 0.4987 | 0.7772 | 0.4679 |
| Added features | 0.8015 | 0.7894 | 0.5081 | 0.7690 | 0.6119 | 0.8668 | 0.7175 |
| Merged | 0.8115 | 0.8012 | 0.5247 | 0.7838 | 0.6286 | 0.8778 | 0.7491 |
| Filtered | 0.8090 | 0.8014 | 0.5203 | 0.7887 | 0.6270 | 0.8764 | 0.7444 |
| Selected | 0.7975 | 0.7851 | 0.5016 | 0.7641 | 0.6056 | 0.8724 | 0.7296 |
| Merged PCA 90% | 0.7640 | 0.7366 | 0.4482 | 0.6904 | 0.5435 | 0.8100 | 0.6078 |
| Merged PCA 95% | 0.7655 | 0.7485 | 0.4522 | 0.7199 | 0.5555 | 0.8279 | 0.6309 |
| Selected PCA 90% | 0.7560 | 0.7288 | 0.4364 | 0.6830 | 0.5326 | 0.8170 | 0.5867 |

**Random Forest (RF)**

| Input set | Acc. | BA | Prec. | Recall | F1 | ROC-AUC | AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kaggle | 0.8540 | 0.7318 | 0.6837 | 0.5258 | 0.5944 | 0.8556 | 0.6811 |
| Added features | 0.8695 | 0.7342 | 0.7744 | 0.5061 | 0.6122 | 0.8688 | 0.7076 |
| Merged | 0.8865 | 0.7659 | 0.8237 | 0.5627 | 0.6686 | 0.8867 | 0.7551 |
| Filtered | 0.8845 | 0.7674 | 0.8056 | 0.5700 | 0.6676 | 0.8837 | 0.7454 |
| Selected | 0.8800 | 0.7756 | 0.7601 | 0.5995 | 0.6703 | 0.8846 | 0.7512 |
| Merged PCA 90% | 0.8425 | 0.6615 | 0.7323 | 0.3563 | 0.4793 | 0.8336 | 0.6307 |
| Merged PCA 95% | 0.8495 | 0.6622 | 0.8011 | 0.3464 | 0.4837 | 0.8559 | 0.6637 |
| Selected PCA 90% | 0.8655 | 0.7253 | 0.7654 | 0.4889 | 0.5967 | 0.8677 | 0.6947 |

**XGBoost (XGB)**

| Input set | Acc. | BA | Prec. | Recall | F1 | ROC-AUC | AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kaggle | 0.7955 | 0.7783 | 0.4984 | 0.7494 | 0.5986 | 0.8715 | 0.7206 |
| Added features | 0.8190 | 0.7958 | 0.5394 | 0.7568 | 0.6299 | 0.8719 | 0.7282 |
| Merged | 0.8390 | 0.8157 | 0.5777 | 0.7764 | 0.6625 | 0.8869 | 0.7632 |
| Filtered | 0.8445 | 0.8246 | 0.5876 | 0.7912 | 0.6743 | 0.8883 | 0.7645 |
| Selected | 0.8325 | 0.8171 | 0.5629 | 0.7912 | 0.6578 | 0.8879 | 0.7563 |
| Merged PCA 90% | 0.8020 | 0.7522 | 0.5103 | 0.6683 | 0.5787 | 0.8388 | 0.6424 |
| Merged PCA 95% | 0.8130 | 0.7811 | 0.5295 | 0.7273 | 0.6128 | 0.8615 | 0.6911 |
| Selected PCA 90% | 0.7965 | 0.7854 | 0.5000 | 0.7666 | 0.6052 | 0.8652 | 0.6934 |

## 6. Effect of adding synthetic and engineered features

Using Kaggle features only, Logistic Regression, Random Forest and XGBoost reach ROC-AUC values of 0.7772, 0.8556 and 0.8715. After adding the new features, the full merged inputs reach 0.8778, 0.8867 and 0.8869. This is an increase of about 0.1006, 0.0311 and 0.0154, respectively. The improvement is largest for Logistic Regression. This suggests that the added behavior and derived variables give useful signals to the models in the generated dataset.

The added-feature set alone achieves ROC-AUC of 0.8668, 0.8688 and 0.8719. However, some of the added variables are derived from Kaggle variables, so this is not a comparison between two completely independent data sources. Also, the generated behavior is partly based on the existing churn label. The results therefore show how well models learn the patterns in the simulated dataset, not how much real-world accuracy would improve if a bank collected the same features.

## 7. Effect of feature selection

Correlation filtering reduces the original inputs from 52 to 38 (26.92% fewer). On XGBoost, ROC-AUC increases slightly from 0.8869 to 0.8883, AP from 0.7632 to 0.7645 and F1 from 0.6625 to 0.6743. This is the best observed ROC-AUC, AP and F1 among the 24 configurations. The improvement is small, so we cannot claim it is statistically significant without repeated testing or uncertainty estimates.

The 17 selected features reduce the original feature count by 67.31% and the encoded dimensions from 74 to 28 (62.16% fewer). XGBoost still reaches ROC-AUC of 0.8879, only 0.0004 below the 38-feature model and 0.0010 above the full merged model. Its AP is 0.7563 and its F1 is 0.6578. Random Forest with the 17 features reaches ROC-AUC 0.8846 and F1 0.6703, compared with 0.8867 and 0.6686 on the full set. Logistic Regression reaches 0.8724 with the 17 features, compared with 0.8778 on the full set.

The results show a useful trade-off. We can use fewer features and still achieve very similar ROC-AUC, especially with tree-based models. The 17-feature set is easier to maintain and explain, while the 38-feature set gives slightly better ranking and F1 in the current XGBoost run. We keep both as candidates instead of assuming that the smallest set is always best.

## 8. Effect of PCA on classification

PCA reduces the full merged input from 74 encoded dimensions to 22 components at the 90% target (90.53% variance retained) or 29 components at the 95% target (95.22% retained). Applying PCA to the 17 selected features reduces the 28 encoded dimensions to 13 components (91.01% retained). However, every PCA configuration has lower ROC-AUC than its corresponding non-PCA configuration for all three models.

For XGBoost, full PCA at 90% reduces ROC-AUC from 0.8869 to 0.8388 and AP from 0.7632 to 0.6424. Full PCA at 95% gives ROC-AUC of 0.8615 and AP of 0.6911. Selected PCA at 90% gives ROC-AUC of 0.8652, compared with 0.8879 before PCA. Similar drops appear for Logistic Regression and Random Forest. These results suggest that the directions with the most variance do not necessarily contain all the information useful for predicting churn. PCA also changes the meaning of the original variables, making business explanations harder. We therefore prefer direct feature selection rather than PCA for the current churn prediction task.

## 9. Current classification candidate and business implications

The filtered XGBoost model has the highest observed ROC-AUC (0.8883) and AP (0.7645). It also achieves accuracy of 84.45%, balanced accuracy of 82.46%, precision of 58.76%, recall of 79.12% and F1 of 0.6743. Based on the 407 actual churn customers in the test set, the saved precision and recall correspond to 322 correctly identified churn customers, 85 missed churn customers and 226 non-churn customers incorrectly flagged. This gives the bank a broad group of customers for a retention campaign.

Random Forest on the full merged features has higher accuracy (88.65%) and precision (82.37%), but recall is only 56.27%. It identifies fewer churn customers, while making fewer unnecessary contacts. If the bank has a limited retention budget, this higher-precision model or a higher probability threshold may be useful. If missing customers is more costly, XGBoost's higher recall may be preferred. The 17-feature XGBoost model is also a practical option because its ranking performance is nearly the same with much fewer original inputs.

These comparisons use the existing test split. Although feature selection and preprocessing were fitted without using that test set, the test results have now been used to compare many configurations. The highest observed score should therefore be treated as a candidate result, not a fully independent final estimate. A new holdout or nested cross-validation is needed before making a strong final performance claim.

## Files and reproducibility

- [feature_selection.ipynb](feature_selection.ipynb): correlation filtering and permutation importance.
- `selected_features.json` (generated): feature sets used for training.
- [ablation_study.ipynb](ablation_study.ipynb): saved comparison tables and plots.
- `results_classification.json` (generated): all 24 model runs and PCA dimensions.

Run `python models/classification/main.py` from the project root.

## Saved figure

Generated after training: `classification_metrics.png`.
