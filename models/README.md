# Model Development

**Owner:** Hung

The results below are from the completed experiments on the supplied dataset. Run the notebooks and scripts to reproduce the results and create checkpoints.

## Overview

We use the Kaggle dataset and synthetic customer behavior data for customer segmentation and churn prediction. The final dataset contains 10,000 customers and 61 columns. Feature analysis covers missing values, distributions and correlations. Clustering and classification use separate feature selection methods because they have different goals.

## Customer segmentation

We compare K-Means and E-Means across 12 input configurations and K from 2 to 12, giving 264 experiments. The final model is K-Means with 13 behavior features and K = 4, the most detailed solution that stays stable when it is refitted on 20 samples (average 0.97). The segments are Engaged Core, Light-use, Declining and Dormant, with churn rates of 12%, 15%, 32% and 44%.

See [clustering](clustering/README.md) for the full comparison.

## Churn prediction

We compare Logistic Regression, Random Forest and XGBoost across eight input configurations with 5-fold cross-validation. XGBoost with 38 filtered features is selected (cross-validated ROC-AUC 0.8906). On the test set it reaches ROC-AUC of 0.8906, PR-AUC of 0.7642 and recall of 0.7936.

See [classification](classification/README.md) and [feature analysis](feature_analysis/README.md) for details. The results are based on synthetic behavior data and require independent evaluation before real-world use.

## How to run

From the project root, install the dependencies:

```bash
python -m pip install -r models/requirements.txt
```

Run `feature_analysis/analyze_features.ipynb`, `clustering/feature_selection.ipynb`, `clustering/main.py`, `clustering/ablation_study.ipynb`, `classification/feature_selection.ipynb`, `classification/tune.py`, `classification/main.py` and `classification/ablation_study.ipynb` in that order. Run the main scripts from the project root:

```bash
python models/clustering/main.py
python models/classification/tune.py
python models/classification/main.py
```

The feature selection notebooks create `selected_features.json`. The main scripts create results JSON files, plots and checkpoints. The ablation notebooks read the results without training again.
