# Churn Prediction

The results below are from the completed experiments on the supplied dataset. Generated files are not included in this package. Run the notebooks and scripts to reproduce the results and create checkpoints.

## Feature selection and preprocessing

We compare Logistic Regression, Random Forest and XGBoost to predict customer churn. The dataset contains 10,000 customers, with 20.37% labeled as churn. We use the same stratified split of 8,000 training and 2,000 test customers for all models.

We start with 52 candidate features. Spearman correlation filtering at 0.85 leaves 38 features. Random Forest and permutation importance reduce this to 17 features using an inner training and validation split of 6,000 and 2,000 customers. The test set is not used for feature selection.

We use median imputation, missing value indicators, log transformation, StandardScaler and one-hot encoding. Preprocessing is fitted on the training data. Balanced sample weights help handle the smaller churn class.

## Model comparison

We compare eight input configurations with three models, giving 24 experiments. The table reports all test metrics. LR means Logistic Regression, RF means Random Forest and XGB means XGBoost.

| Dataset | Model | Features | Dimensions | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kaggle | LR | 10 | 13 | 0.7135 | 0.7086 | 0.3872 | 0.7002 | 0.4987 | 0.7772 | 0.4679 |
| Kaggle | RF | 10 | 13 | 0.8540 | 0.7318 | 0.6837 | 0.5258 | 0.5944 | 0.8556 | 0.6811 |
| Kaggle | XGB | 10 | 13 | 0.7955 | 0.7783 | 0.4984 | 0.7494 | 0.5986 | 0.8715 | 0.7206 |
| Synthetic | LR | 42 | 61 | 0.8015 | 0.7894 | 0.5081 | 0.7690 | 0.6119 | 0.8668 | 0.7175 |
| Synthetic | RF | 42 | 61 | 0.8695 | 0.7342 | 0.7744 | 0.5061 | 0.6122 | 0.8688 | 0.7076 |
| Synthetic | XGB | 42 | 61 | 0.8190 | 0.7958 | 0.5394 | 0.7568 | 0.6299 | 0.8719 | 0.7282 |
| Merged | LR | 52 | 74 | 0.8115 | 0.8012 | 0.5247 | 0.7838 | 0.6286 | 0.8778 | 0.7491 |
| Merged | RF | 52 | 74 | 0.8865 | 0.7659 | 0.8237 | 0.5627 | 0.6686 | 0.8867 | 0.7551 |
| Merged | XGB | 52 | 74 | 0.8390 | 0.8157 | 0.5777 | 0.7764 | 0.6625 | 0.8869 | 0.7632 |
| Merged PCA 90% | LR | 52 | 22 | 0.7640 | 0.7366 | 0.4482 | 0.6904 | 0.5435 | 0.8100 | 0.6078 |
| Merged PCA 90% | RF | 52 | 22 | 0.8380 | 0.6550 | 0.7085 | 0.3464 | 0.4653 | 0.8336 | 0.6255 |
| Merged PCA 90% | XGB | 52 | 22 | 0.8005 | 0.7522 | 0.5074 | 0.6708 | 0.5778 | 0.8369 | 0.6439 |
| Merged PCA 95% | LR | 52 | 29 | 0.7655 | 0.7485 | 0.4522 | 0.7199 | 0.5555 | 0.8279 | 0.6309 |
| Merged PCA 95% | RF | 52 | 29 | 0.8495 | 0.6586 | 0.8155 | 0.3366 | 0.4765 | 0.8559 | 0.6650 |
| Merged PCA 95% | XGB | 52 | 29 | 0.8170 | 0.7882 | 0.5365 | 0.7396 | 0.6219 | 0.8624 | 0.6929 |
| Filtered | LR | 38 | 56 | 0.8090 | 0.8014 | 0.5203 | 0.7887 | 0.6270 | 0.8764 | 0.7444 |
| Filtered | RF | 38 | 56 | 0.8845 | 0.7674 | 0.8056 | 0.5700 | 0.6676 | 0.8837 | 0.7454 |
| Filtered | XGB | 38 | 56 | 0.8445 | 0.8246 | 0.5876 | 0.7912 | 0.6743 | 0.8883 | 0.7645 |
| Selected | LR | 17 | 28 | 0.7975 | 0.7851 | 0.5016 | 0.7641 | 0.6056 | 0.8724 | 0.7296 |
| Selected | RF | 17 | 28 | 0.8800 | 0.7756 | 0.7601 | 0.5995 | 0.6703 | 0.8846 | 0.7512 |
| Selected | XGB | 17 | 28 | 0.8325 | 0.8171 | 0.5629 | 0.7912 | 0.6578 | 0.8879 | 0.7563 |
| Selected PCA 90% | LR | 17 | 13 | 0.7560 | 0.7288 | 0.4364 | 0.6830 | 0.5326 | 0.8170 | 0.5867 |
| Selected PCA 90% | RF | 17 | 13 | 0.8700 | 0.7355 | 0.7753 | 0.5086 | 0.6142 | 0.8667 | 0.6896 |
| Selected PCA 90% | XGB | 17 | 13 | 0.7935 | 0.7817 | 0.4952 | 0.7617 | 0.6002 | 0.8638 | 0.6923 |

## Results

Adding synthetic behavior and engineered features improves ROC-AUC compared with the Kaggle baseline. XGBoost with 38 filtered features achieves ROC-AUC of 0.8883, PR-AUC of 0.7645, precision of 58.76% and recall of 79.12%. With 17 selected features, XGBoost maintains a similar ROC-AUC of 0.8879.

Random Forest with all merged features has precision of 82.37% and recall of 56.27%. It may be useful when false positive predictions are costly. XGBoost identifies a larger share of churn customers.

PCA reduces the full encoded input from 74 dimensions to 22 or 29 dimensions. It reduces the selected input from 28 to 13 dimensions. However, it reduces ROC-AUC for all three models in these comparisons. Direct feature selection keeps the original features easier to explain.

## Limitations

The behavioral data is synthetic and depends on assumptions about customer behavior and churn. The same test set is used to compare configurations. Independent evaluation is needed before making claims about real-world banking performance.

## How to run

Run `feature_selection.ipynb`, then `python models/classification/main.py` from the project root. Open `ablation_study.ipynb` after training. The script generates `results_classification.json` and `classification_metrics.png`.


## Model checkpoints


Each of the eight input configurations saves a separate checkpoint for each classifier in `checkpoints/<run_id>/<dataset>/<model>.joblib`. The checkpoint includes the trained model, feature list, fitted preprocessing, optional PCA and evaluation metrics. Running `main.py` again reuses completed checkpoints from the same run. `best_model.joblib` is selected by ROC-AUC and then PR-AUC. Use `../inference.py` for prediction; see the [model README](../README.md) for commands.
