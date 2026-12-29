# Churn classification

We compare Logistic Regression (LR), Random Forest (RF) and XGBoost (XGB) to predict annual churn. The main dataset contains 10,000 customers, of whom 20.37% churned. The stored stratified split contains 8,000 training and 2,000 test customers.

## Feature selection and preprocessing

Feature engineering expands the dataset from 46 to 61 columns. We exclude customer ID, churn, split, two dates and four RFM outputs, leaving 52 candidate predictors. The training set is divided into 6,000 fit and 2,000 validation customers for feature selection. We remove constant and redundant numeric features using absolute Spearman correlation above 0.85, keeping the first feature in the ordered list. This leaves 38 features. A random forest and permutation importance on the inner validation set then retain 17 features whose mean ROC-AUC decrease is at least 0.001 (two repeats, seed 42).

| Feature set | Features | Description |
| --- | ---: | --- |
| Kaggle | 10 | Original profile predictors |
| Synthetic | 37 | Generated behavior and derived behavioral features for the same customers |
| Merged | 52 | Original, generated and engineered predictors |
| Filtered | 38 | Merged set after correlation filtering |
| Selected | 17 | Filtered set after permutation importance |

The Synthetic feature set is not the earlier standalone synthetic dataset. PCA with 90% or 95% retained variance is tested on the Merged set, and PCA with 90% on the Selected set. The exact feature lists are in [selected_features.json](selected_features.json).

Before feature selection, we examine missing values, skewness and correlations in the 8,000 training customers. Average pending days is missing in 94.31% of records, while average resolution time and satisfaction are each missing in 53.93%. These values often have no business meaning for customers without relevant complaints. We therefore handle them during preprocessing rather than remove the customers.

Several variables are highly correlated, including total and successful transactions (0.9998), total and average monthly complaints (0.9976), and annual and average monthly spending (0.9846). Recency has a skewness of 4.50, while the last-three-month login ratio has a skewness of 7.36. These findings motivate correlation filtering and log transformation. The detailed analysis is available in [analyze_features.ipynb](../feature_analysis/analyze_features.ipynb).

Numeric preprocessing uses a log transform for nonnegative features with skewness above 2, median imputation with missing indicators and standard scaling. Categorical features use one-hot encoding. Preprocessing and PCA are fitted inside each cross-validation fold. Balanced sample weights address class imbalance without adding artificial customers. The classification threshold is 0.5.

## Evaluation and tuning

We use five-fold stratified cross-validation on the training set (seed 42). `tune.py` compares 22 hyperparameter settings on the Filtered set: 4 for LR, 6 for RF and 12 for XGB. The best settings are reused for the eight input configurations.

| Model | Best settings |
| --- | --- |
| LR | C = 0.1 |
| RF | 200 trees, min_samples_leaf = 5, max_features = sqrt |
| XGB | 300 trees, max_depth = 4, learning_rate = 0.03, subsample = 0.8, colsample_bytree = 0.8 |

The selection rule chooses the model with the fewest original features whose ROC-AUC is within one standard error of the best result. Only the selected model is evaluated on the test set in the current pipeline.

## Cross-validation results

The table contains all 24 model and input configurations. Dimensions are the number of columns after preprocessing or PCA. ROC-AUC is reported as the mean ± standard error across five folds. AP is average precision (stored as `pr_auc` in the results).

| Dataset | Model | Features | Dimensions | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kaggle | LR | 10 | 13 | 0.7094 | 0.7009 | 0.3818 | 0.6865 | 0.4905 | 0.7670 ± 0.0040 | 0.4554 |
| Kaggle | RF | 10 | 13 | 0.8403 | 0.7595 | 0.6057 | 0.6233 | 0.6140 | 0.8569 ± 0.0018 | 0.6714 |
| Kaggle | XGB | 10 | 13 | 0.8079 | 0.7830 | 0.5201 | 0.7411 | 0.6112 | 0.8647 ± 0.0019 | 0.7028 |
| Synthetic | LR | 37 | 50 | 0.7079 | 0.6910 | 0.3768 | 0.6626 | 0.4803 | 0.7592 ± 0.0056 | 0.4814 |
| Synthetic | RF | 37 | 50 | 0.8024 | 0.6456 | 0.5213 | 0.3810 | 0.4401 | 0.7579 ± 0.0064 | 0.4796 |
| Synthetic | XGB | 37 | 50 | 0.7448 | 0.7028 | 0.4169 | 0.6319 | 0.5022 | 0.7699 ± 0.0034 | 0.5050 |
| Merged | LR | 52 | 74 | 0.8119 | 0.7997 | 0.5259 | 0.7791 | 0.6278 | 0.8779 ± 0.0038 | 0.7174 |
| Merged | RF | 52 | 74 | 0.8592 | 0.7683 | 0.6681 | 0.6147 | 0.6402 | 0.8802 ± 0.0047 | 0.7163 |
| Merged | XGB | 52 | 74 | 0.8341 | 0.8059 | 0.5699 | 0.7583 | 0.6507 | 0.8890 ± 0.0016 | 0.7425 |
| Merged PCA 90% | LR | 52 | 22 | 0.7618 | 0.7308 | 0.4451 | 0.6785 | 0.5374 | 0.8149 ± 0.0038 | 0.5941 |
| Merged PCA 90% | RF | 52 | 22 | 0.8344 | 0.6933 | 0.6294 | 0.4552 | 0.5278 | 0.8309 ± 0.0077 | 0.6131 |
| Merged PCA 90% | XGB | 52 | 22 | 0.8009 | 0.7510 | 0.5088 | 0.6669 | 0.5771 | 0.8388 ± 0.0052 | 0.6338 |
| Merged PCA 95% | LR | 52 | 29 | 0.7671 | 0.7483 | 0.4551 | 0.7166 | 0.5564 | 0.8304 ± 0.0024 | 0.6155 |
| Merged PCA 95% | RF | 52 | 29 | 0.8433 | 0.7012 | 0.6665 | 0.4613 | 0.5447 | 0.8430 ± 0.0063 | 0.6360 |
| Merged PCA 95% | XGB | 52 | 29 | 0.8139 | 0.7706 | 0.5332 | 0.6975 | 0.6043 | 0.8541 ± 0.0026 | 0.6597 |
| Filtered | LR | 38 | 56 | 0.8136 | 0.8022 | 0.5289 | 0.7828 | 0.6312 | 0.8786 ± 0.0031 | 0.7187 |
| Filtered | RF | 38 | 56 | 0.8569 | 0.7695 | 0.6571 | 0.6221 | 0.6390 | 0.8827 ± 0.0045 | 0.7199 |
| **Filtered** | **XGB** | **38** | **56** | **0.8350** | **0.8069** | **0.5716** | **0.7595** | **0.6523** | **0.8906 ± 0.0015** | **0.7440** |
| Selected | LR | 17 | 28 | 0.8046 | 0.7924 | 0.5137 | 0.7718 | 0.6167 | 0.8711 ± 0.0021 | 0.7050 |
| Selected | RF | 17 | 28 | 0.8505 | 0.7806 | 0.6263 | 0.6626 | 0.6437 | 0.8789 ± 0.0025 | 0.7207 |
| Selected | XGB | 17 | 28 | 0.8275 | 0.8038 | 0.5560 | 0.7638 | 0.6435 | 0.8852 ± 0.0011 | 0.7357 |
| Selected PCA 90% | LR | 17 | 13 | 0.7536 | 0.7293 | 0.4342 | 0.6883 | 0.5324 | 0.8140 ± 0.0014 | 0.5774 |
| Selected PCA 90% | RF | 17 | 13 | 0.8478 | 0.7446 | 0.6423 | 0.5706 | 0.6043 | 0.8572 ± 0.0028 | 0.6584 |
| Selected PCA 90% | XGB | 17 | 13 | 0.7997 | 0.7725 | 0.5061 | 0.7264 | 0.5965 | 0.8596 ± 0.0024 | 0.6612 |

The 38-feature XGBoost model has the highest ROC-AUC and AP. The one-standard-error cutoff is about 0.8891, so the 17-feature version (0.8852) is not selected. Using only original profiles gives XGBoost ROC-AUC 0.8647; using only simulated behavior gives 0.7699. Combining them raises it to 0.8890, and filtering raises it to 0.8906. PCA reduces performance in the tested classification configurations. The full results, including accuracy and balanced accuracy, are in [results_classification.json](results_classification.json).

## Traditional baselines

RFM uses logistic regression on recency, frequency and monetary scores. The WoE scorecard bins numeric variables into ten quantile groups, converts them to Weight of Evidence and keeps variables with Information Value of at least 0.02. The scorecard preprocessing and selection are repeated within each fold.

| Method | Precision | Recall | ROC-AUC ± SE | AP |
| --- | ---: | ---: | ---: | ---: |
| RFM scores | 0.2715 | 0.5049 | 0.6054 ± 0.0067 | 0.2837 |
| WoE, 10 profile features | 0.4609 | 0.7466 | 0.8442 ± 0.0041 | 0.6567 |
| WoE, 38 features | 0.5277 | 0.7779 | 0.8792 ± 0.0034 | 0.7250 |
| XGBoost, 38 features | 0.5716 | 0.7595 | 0.8906 ± 0.0015 | 0.7440 |

XGBoost is ahead of the WoE scorecard by 0.0114 in ROC-AUC with the same inputs. The scorecard remains a reasonable option when simple explanations are important. See [08_traditional_baselines.ipynb](../../eda/08_traditional_baselines.ipynb).

## Test results

The selected model is fitted on 8,000 training customers and tested on 2,000 customers. The intervals use 1,000 bootstrap samples, as reported in the final project report.

| Metric | Test value | 95% interval |
| --- | ---: | --- |
| ROC-AUC | 0.8906 | 0.8701–0.9082 |
| Average precision | 0.7642 | 0.7254–0.8013 |
| Accuracy | 0.8390 | 0.8235–0.8555 |
| Balanced accuracy | 0.8221 | — |
| Precision | 0.5758 | 0.5349–0.6147 |
| Recall | 0.7936 | 0.7556–0.8337 |
| F1 | 0.6674 | — |

| Actual / predicted | Stay | Churn |
| --- | ---: | ---: |
| Stay | 1,355 | 238 |
| Churn | 84 | 323 |

The model identifies 323 of the 407 churners. The report also ranks the mean absolute model contributions in log-odds on the test set.

| Feature | Mean absolute contribution |
| --- | ---: |
| Product group | 0.721 |
| Age | 0.676 |
| Country | 0.236 |
| Gender | 0.215 |
| Failed transaction rate | 0.187 |
| Complaint resolution time | 0.175 |
| Satisfaction score | 0.158 |
| Monthly app logins | 0.147 |
| Balance | 0.130 |
| Login trend | 0.127 |

These contributions explain model predictions, not causal effects. See [results_test.json](results_test.json) and Sections 4 and 6 of the [final report](../../docs/Business%20Analytics-1.pdf).

## Limitations

The simulated behavior partly depends on the churn label. The improvement from these features demonstrates the pipeline, not the performance expected at a real bank. Feature selection and tuning were performed on the training set, including rows later used in cross-validation. These results are not nested cross-validation estimates. An earlier version also compared configurations on the current test set, so the test set is not completely unseen across the project history. Independent validation is needed.

## How to run

Run [feature_selection.ipynb](feature_selection.ipynb) to rebuild the feature lists, then run the scripts from the project root:

```bash
python models/classification/tune.py
python models/classification/main.py
```

Open [ablation_study.ipynb](ablation_study.ipynb) to review the comparisons. The scripts save `tuning.json`, `results_classification.json`, `results_test.json`, `classification_metrics.png` and model checkpoints. Each configuration has a checkpoint in `checkpoints/<dataset>/<model>.joblib`. The selected model is saved as `best_model.joblib` and is already included in the repository. See the [main README](../../README.md#inference) for inference and checkpoint handling.
