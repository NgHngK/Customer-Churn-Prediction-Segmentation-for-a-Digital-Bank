# Model Development

**Owner:** Hung

The results below are from the completed experiments on the supplied dataset. Generated files are not included in this package. Run the notebooks and scripts to reproduce the results and create checkpoints.

## Overview

We use the Kaggle dataset and synthetic customer behavior data for customer segmentation and churn prediction. The final dataset contains 10,000 customers and 61 columns. Feature analysis covers missing values, distributions and correlations. Clustering and classification use separate feature selection methods because they have different goals.

## Customer segmentation

We compare K-Means and E-Means across 11 input and preprocessing configurations and K values from 2 to 12, giving 242 experiments. K-Means with 20 selected features, StandardScaler and K = 2 is selected. It achieves Silhouette Score of 0.4055, Reference Silhouette of 0.3064 and stability of 0.9995. The smaller cluster contains 538 customers with low activity and a churn rate of about 44.1%. The remaining 9,462 customers have a churn rate of about 19.0%. The difference in cluster sizes limits the detail of the segmentation.

See [clustering](clustering/README.md) for the full comparison.

## Churn prediction

We compare Logistic Regression, Random Forest and XGBoost across eight input configurations. XGBoost with 38 filtered features has the highest ROC-AUC (0.8883) and PR-AUC (0.7645). The 17-feature XGBoost model achieves a similar ROC-AUC of 0.8879. PCA reduces input dimensions but does not improve ROC-AUC in these tests. Random Forest offers higher precision at lower recall in the full merged configuration.

See [classification](classification/README.md) and [feature analysis](feature_analysis/README.md) for details. The results are based on synthetic behavior data and require independent evaluation before real-world use.

## How to run

From the project root, install the dependencies:

```bash
python -m pip install -r models/requirements.txt
```

Run `feature_analysis/analyze_features.ipynb`, `clustering/feature_selection.ipynb`, `clustering/main.py`, `clustering/ablation_study.ipynb`, `classification/feature_selection.ipynb`, `classification/main.py` and `classification/ablation_study.ipynb` in that order. Run the main scripts from the project root:

```bash
python models/clustering/main.py
python models/classification/main.py
```

The feature selection notebooks create `selected_features.json`. The main scripts create results JSON files, plots and checkpoints. The ablation notebooks read the results without training again.
