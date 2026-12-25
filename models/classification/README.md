# Churn Prediction

The results below are from the completed experiments on the supplied dataset. Generated files are not included in this package. Run the notebooks and scripts to reproduce the results and create checkpoints.

## Feature selection and preprocessing

We compare Logistic Regression, Random Forest and XGBoost to predict customer churn. The dataset contains 10,000 customers, with 20.37% labeled as churn. We use the same stratified split of 8,000 training and 2,000 test customers for all models.

We start with 52 candidate features. Spearman correlation filtering at 0.85 leaves 38 features. Random Forest and permutation importance reduce this to 17 features using an inner split of the training customers. The Synthetic set contains 37 behavior features only; columns derived from the Kaggle profile, such as `age_group`, are not in it.

We use median imputation, missing value indicators, log transformation, StandardScaler and one-hot encoding, fitted inside each fold. Balanced sample weights handle the smaller churn class. We use weights instead of SMOTE because they add no artificial customers.

## Tuning and model choice

`tune.py` compares 22 parameter settings with 5-fold cross-validation on the 8,000 training customers and saves the best ones in `tuning.json`. `main.py` then compares eight input configurations with three models, also by cross-validation. The rule takes the smallest feature set whose ROC-AUC is within one standard error of the best. Only the chosen model is scored on the 2,000 test customers.

The table reports cross-validation averages (± standard error). LR means Logistic Regression, RF means Random Forest and XGB means XGBoost.

| Dataset | Model | Features | Dimensions | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kaggle | LR | 10 | 13 | 0.3818 | 0.6865 | 0.4905 | 0.7670 ± 0.0040 | 0.4554 |
| Kaggle | RF | 10 | 13 | 0.6057 | 0.6233 | 0.6140 | 0.8569 ± 0.0018 | 0.6714 |
| Kaggle | XGB | 10 | 13 | 0.5201 | 0.7411 | 0.6112 | 0.8647 ± 0.0019 | 0.7028 |
| Synthetic | LR | 37 | 50 | 0.3768 | 0.6626 | 0.4803 | 0.7592 ± 0.0056 | 0.4814 |
| Synthetic | RF | 37 | 50 | 0.5213 | 0.3810 | 0.4401 | 0.7579 ± 0.0064 | 0.4796 |
| Synthetic | XGB | 37 | 50 | 0.4169 | 0.6319 | 0.5022 | 0.7699 ± 0.0034 | 0.5050 |
| Merged | LR | 52 | 74 | 0.5259 | 0.7791 | 0.6278 | 0.8779 ± 0.0038 | 0.7174 |
| Merged | RF | 52 | 74 | 0.6681 | 0.6147 | 0.6402 | 0.8802 ± 0.0047 | 0.7163 |
| Merged | XGB | 52 | 74 | 0.5699 | 0.7583 | 0.6507 | 0.8890 ± 0.0016 | 0.7425 |
| Merged PCA 90% | LR | 52 | 22 | 0.4451 | 0.6785 | 0.5374 | 0.8149 ± 0.0038 | 0.5941 |
| Merged PCA 90% | RF | 52 | 22 | 0.6294 | 0.4552 | 0.5278 | 0.8309 ± 0.0077 | 0.6131 |
| Merged PCA 90% | XGB | 52 | 22 | 0.5088 | 0.6669 | 0.5771 | 0.8388 ± 0.0052 | 0.6338 |
| Merged PCA 95% | LR | 52 | 29 | 0.4551 | 0.7166 | 0.5564 | 0.8304 ± 0.0024 | 0.6155 |
| Merged PCA 95% | RF | 52 | 29 | 0.6665 | 0.4613 | 0.5447 | 0.8430 ± 0.0063 | 0.6360 |
| Merged PCA 95% | XGB | 52 | 29 | 0.5332 | 0.6975 | 0.6043 | 0.8541 ± 0.0026 | 0.6597 |
| Filtered | LR | 38 | 56 | 0.5289 | 0.7828 | 0.6312 | 0.8786 ± 0.0031 | 0.7187 |
| Filtered | RF | 38 | 56 | 0.6571 | 0.6221 | 0.6390 | 0.8827 ± 0.0045 | 0.7199 |
| Filtered | XGB | 38 | 56 | 0.5716 | 0.7595 | 0.6523 | 0.8906 ± 0.0015 | 0.7440 |
| Selected | LR | 17 | 28 | 0.5137 | 0.7718 | 0.6167 | 0.8711 ± 0.0021 | 0.7050 |
| Selected | RF | 17 | 28 | 0.6263 | 0.6626 | 0.6437 | 0.8789 ± 0.0025 | 0.7207 |
| Selected | XGB | 17 | 28 | 0.5560 | 0.7638 | 0.6435 | 0.8852 ± 0.0011 | 0.7357 |
| Selected PCA 90% | LR | 17 | 13 | 0.4342 | 0.6883 | 0.5324 | 0.8140 ± 0.0014 | 0.5774 |
| Selected PCA 90% | RF | 17 | 13 | 0.6423 | 0.5706 | 0.6043 | 0.8572 ± 0.0028 | 0.6584 |
| Selected PCA 90% | XGB | 17 | 13 | 0.5061 | 0.7264 | 0.5965 | 0.8596 ± 0.0024 | 0.6612 |

## Results

XGBoost with 38 filtered features is selected. The 17-feature version is simpler but scores 0.8852 against 0.8906, more than one standard error lower.

| Test set (selected model) | Value | 95% bootstrap interval |
| --- | --- | --- |
| ROC-AUC | 0.8906 | 0.870 to 0.908 |
| PR-AUC | 0.7642 | 0.725 to 0.801 |
| Precision / recall / F1 at 0.5 | 0.5758 / 0.7936 / 0.6674 | |

Behavior features alone reach ROC-AUC of 0.7699 and the Kaggle profile alone 0.8647. Together they reach 0.8890. The behavior was generated partly from the churn label, so this gain shows that the pipeline can use such signals. It does not prove that they predict churn at a real bank.

PCA lowers ROC-AUC for all three models.

## Limitations

The behavioral data is synthetic and depends on assumptions about customer behavior and churn. An earlier version of this project compared configurations on this test set, so it is not completely unseen. Feature selection used the training customers, including rows that later serve as validation folds. Independent evaluation is needed before making claims about real-world banking performance.

## How to run

Run `feature_selection.ipynb`, then `python models/classification/tune.py` and `python models/classification/main.py` from the project root. Open `ablation_study.ipynb` after training. The script generates `results_classification.json`, `results_test.json` and `classification_metrics.png`.


## Model checkpoints


Each of the eight input configurations saves a separate checkpoint for each classifier in `checkpoints/<dataset>/<model>.joblib`. The checkpoint includes the trained model, feature list, fitted preprocessing, optional PCA and evaluation metrics. Running `main.py` again reuses completed checkpoints from the same run. `best_model.joblib` is the selected model with its test metrics. Use `../inference.py` for prediction; see the [model README](../README.md) for commands.
