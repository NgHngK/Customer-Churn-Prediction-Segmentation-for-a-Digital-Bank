# Churn Prediction

## 1. Overview

Churn prediction aims to identify customers who may stop using banking services.

We compare Logistic Regression, Random Forest and XGBoost. Logistic Regression provides a simple baseline. Random Forest combines multiple decision trees, while XGBoost builds trees step by step to improve prediction results.

The dataset contains 10,000 customers. About 20.37% belong to the churn class.

We use a fixed stratified split of 8,000 training customers and 2,000 test customers so that all models are evaluated using the same data.

## 2. Feature selection

After removing IDs, dates, the target and other columns that are not used for training, we have 52 candidate features.

We first remove redundant numerical features using Spearman correlation. An absolute correlation above 0.85 is used as the filtering threshold.

We then use Random Forest and Permutation Importance to measure how much each feature contributes to churn prediction.

The training set is divided into 6,000 customers for fitting the selection model and 2,000 customers for validation.

Permutation Importance measures the decrease in validation ROC-AUC when the values of a feature are randomly shuffled. Features with an average ROC-AUC decrease of at least 0.001 are kept.

| Selection stage | Features |
|---|---:|
| All candidates | 52 |
| After correlation filtering | 38 |
| After Permutation Importance | 17 |

The selected features include:

- Product group and number of products.
- Age, age group, country and gender.
- Balance and balance-to-income ratio.
- Average CSAT score and complaint resolution time.
- Inactive customers aged 50 or above.
- Failed transaction rate and failed transaction count.
- ATM transactions and mobile transaction share.
- Average monthly complaints and net cash flow.

These features describe different aspects of customer profiles, banking activity and service experience.

Feature selection is performed using training and validation data without using the test set.

## 3. Preprocessing and class imbalance

The features have different scales, missing values and data types.

We use median imputation, missing value indicators, log transformation, StandardScaler and One-Hot Encoding to prepare the data.

The preprocessing methods are fitted on the training set and then applied to the test set.

Since only about one fifth of customers belong to the churn class, a model can achieve high accuracy by predicting most customers as non-churn.

We use balanced sample weights during training to give more importance to the minority class.

## 4. Evaluation metrics

We use several metrics because accuracy alone does not provide enough information for an imbalanced classification problem.

Accuracy measures the percentage of correct predictions. Balanced Accuracy gives equal importance to the two classes.

Precision measures how many customers predicted as churn actually churn. This is important when retention campaigns have limited resources.

Recall measures how many actual churn customers are correctly identified. Higher recall helps the bank find more customers who may leave.

F1-score combines Precision and Recall into a single measure.

ROC-AUC measures how well a model ranks churn customers above non-churn customers across different decision thresholds.

PR-AUC measures performance based on Precision and Recall. It is particularly useful when the positive class is smaller than the negative class.

We consider ROC-AUC and PR-AUC together with Precision, Recall and F1-score when comparing the models.

## 5. Ablation study

We compare eight input configurations using the same three models.

The purpose is to measure whether synthetic data, feature selection and dimensionality reduction improve churn prediction.

| Feature set | Original features | Input dimensions |
|---|---:|---:|
| Kaggle | 10 | 13 |
| Synthetic and engineered | 42 | 61 |
| Full merged | 52 | 74 |
| Full merged PCA 90% | 52 | 22 |
| Full merged PCA 95% | 52 | 29 |
| Correlation filtered | 38 | 56 |
| Selected | 17 | 28 |
| Selected PCA 90% | 17 | 13 |

The input dimensions can be higher than the number of original features because of One-Hot Encoding and missing value indicators.

PCA reduces the number of input dimensions by combining features into new components.

## 6. ROC-AUC comparison

| Feature set | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Kaggle | 0.7772 | 0.8556 | 0.8715 |
| Synthetic and engineered | 0.8668 | 0.8688 | 0.8719 |
| Full merged | 0.8778 | 0.8867 | 0.8869 |
| Full merged PCA 90% | 0.8100 | 0.8336 | 0.8369 |
| Full merged PCA 95% | 0.8279 | 0.8559 | 0.8624 |
| Correlation filtered | 0.8764 | 0.8837 | 0.8883 |
| Selected | 0.8724 | 0.8846 | 0.8879 |
| Selected PCA 90% | 0.8170 | 0.8667 | 0.8638 |

Adding synthetic and engineered features improves ROC-AUC for all three models when compared with the Kaggle baseline.

Logistic Regression improves from 0.7772 to 0.8778 using the full merged feature set. Random Forest improves from 0.8556 to 0.8867.

XGBoost achieves its highest ROC-AUC of 0.8883 using 38 correlation-filtered features.

## 7. Detailed model results

| Feature set | Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Kaggle | LR | .7135 | .7086 | .3872 | .7002 | .4987 | .7772 | .4679 |
| Kaggle | RF | .8540 | .7318 | .6837 | .5258 | .5944 | .8556 | .6811 |
| Kaggle | XGB | .7955 | .7783 | .4984 | .7494 | .5986 | .8715 | .7206 |
| Synthetic | LR | .8015 | .7894 | .5081 | .7690 | .6119 | .8668 | .7175 |
| Synthetic | RF | .8695 | .7342 | .7744 | .5061 | .6122 | .8688 | .7076 |
| Synthetic | XGB | .8190 | .7958 | .5394 | .7568 | .6299 | .8719 | .7282 |
| Merged | LR | .8115 | .8012 | .5247 | .7838 | .6286 | .8778 | .7491 |
| Merged | RF | .8865 | .7659 | .8237 | .5627 | .6686 | .8867 | .7551 |
| Merged | XGB | .8390 | .8157 | .5777 | .7764 | .6625 | .8869 | .7632 |
| Merged PCA 90% | LR | .7640 | .7366 | .4482 | .6904 | .5435 | .8100 | .6078 |
| Merged PCA 90% | RF | .8380 | .6550 | .7085 | .3464 | .4653 | .8336 | .6255 |
| Merged PCA 90% | XGB | .8005 | .7522 | .5074 | .6708 | .5778 | .8369 | .6439 |
| Merged PCA 95% | LR | .7655 | .7485 | .4522 | .7199 | .5555 | .8279 | .6309 |
| Merged PCA 95% | RF | .8495 | .6586 | .8155 | .3366 | .4765 | .8559 | .6650 |
| Merged PCA 95% | XGB | .8170 | .7882 | .5365 | .7396 | .6219 | .8624 | .6929 |
| Filtered | LR | .8090 | .8014 | .5203 | .7887 | .6270 | .8764 | .7444 |
| Filtered | RF | .8845 | .7674 | .8056 | .5700 | .6676 | .8837 | .7454 |
| Filtered | XGB | .8445 | .8246 | .5876 | .7912 | .6743 | .8883 | .7645 |
| Selected | LR | .7975 | .7851 | .5016 | .7641 | .6056 | .8724 | .7296 |
| Selected | RF | .8800 | .7756 | .7601 | .5995 | .6703 | .8846 | .7512 |
| Selected | XGB | .8325 | .8171 | .5629 | .7912 | .6578 | .8879 | .7563 |
| Selected PCA 90% | LR | .7560 | .7288 | .4364 | .6830 | .5326 | .8170 | .5867 |
| Selected PCA 90% | RF | .8700 | .7355 | .7753 | .5086 | .6142 | .8667 | .6896 |
| Selected PCA 90% | XGB | .7935 | .7817 | .4952 | .7617 | .6002 | .8638 | .6923 |

LR: Logistic Regression. RF: Random Forest. XGB: XGBoost.

## 8. Effect of feature selection

Feature selection reduces the original input from 52 to 17 features, a reduction of 67.31%.

XGBoost with 17 selected features achieves a ROC-AUC of 0.8879, compared with 0.8869 using all 52 features.

Random Forest achieves a ROC-AUC of 0.8846 using the selected features, compared with 0.8867 using the full merged data.

These results show that a smaller feature set can maintain similar prediction performance.

The 38 filtered features provide the best overall XGBoost results, while the 17 selected features provide a simpler alternative with a small decrease in PR-AUC and F1-score.

## 9. Effect of PCA

PCA reduces the full encoded input from 74 dimensions to 22 dimensions while retaining 90.53% of the variance. With a 95% variance target, it keeps 29 dimensions and retains 95.22% of the variance.

When applied to the selected feature set, PCA reduces 28 encoded dimensions to 13 components and retains 91.01% of the variance.

However, PCA reduces ROC-AUC for all three models in the tested configurations.

For XGBoost, ROC-AUC decreases from 0.8869 with the full merged features to 0.8369 with PCA at 90% and 0.8624 with PCA at 95%.

This suggests that some information useful for churn prediction may be lost during dimensionality reduction. PCA is based on variance and does not directly select information related to churn.

We prefer direct feature selection because it maintains better prediction performance and keeps the original features easier to explain.

## 10. Model choice

XGBoost with 38 filtered features gives the strongest overall results among the tested configurations.

| Metric | Result |
|---|---:|
| Accuracy | 84.45% |
| Balanced Accuracy | 82.46% |
| Precision | 58.76% |
| Recall | 79.12% |
| F1-score | 0.6743 |
| ROC-AUC | 0.8883 |
| PR-AUC | 0.7645 |

The model identifies about 79% of churn customers. About 59% of customers predicted as churn actually belong to the churn class.

Random Forest provides a different trade-off. Using all merged features, it achieves a higher Precision of 82.37%, but its Recall is lower at 56.27%.

Random Forest may therefore be useful when retention resources are limited and false positive predictions are costly. XGBoost is more suitable when identifying a larger share of churn customers is the main goal.

## 11. Limitations

The behavioral data is synthetic and is generated using assumptions about customer profiles and churn behavior. The results measure model performance within this simulated dataset.

The experiments also use the same test set for comparison. An additional independent evaluation would be needed to confirm the performance of the chosen model.

The reported scores should therefore not be treated as evidence of real-world banking performance.

## 12. Results and execution

Run `feature_selection.ipynb` first to generate the feature lists. Then run `main.py` to train and evaluate the models.

The complete results are stored in `results_classification.json`. The notebook `ablation_study.ipynb` reads these results and displays the comparisons.

![Classification metrics](classification_metrics.png)
