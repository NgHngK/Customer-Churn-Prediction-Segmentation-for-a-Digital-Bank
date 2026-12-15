# Model Development

**Previous run:** Numerical findings below are from the earlier V3 run. Generated output files have been removed. Run the notebooks and scripts to obtain fresh results.


## Modeling objectives and data preparation

This project has two main modeling tasks. The first task is customer segmentation, which uses clustering to find groups of customers with similar banking behavior. The second task is churn prediction, which uses classification to identify customers who may leave the bank. The two tasks have different goals, so they do not need to use the same set of input features. We use K-Means and plan to compare it with E-Means for segmentation. For churn prediction, we compare Logistic Regression, Random Forest and XGBoost.

The final dataset (`final_features.csv`) contains 10,000 customers and 61 columns. It combines the original Kaggle customer data with generated transaction, app usage and complaint data. The merged dataset contains 46 columns, including the 12 original Kaggle columns. Feature engineering adds 10 derived features, four RFM analysis columns and one train/test split column. For classification, we remove the customer ID, churn label, split, two date fields and four RFM columns from the input candidates. This leaves 52 features: 10 original Kaggle predictors and 42 added features. The added group includes both synthetic behavior and features derived from Kaggle data. It is not a purely synthetic dataset.

The churn label is used as the target only for classification. Of the 10,000 customers, 2,037 (20.37%) are labeled as churned. We use a fixed stratified 80/20 split, with 8,000 training customers (1,630 churned, 20.38%) and 2,000 test customers (407 churned, 20.35%). For feature selection, the training set is further divided into 6,000 fitting customers and 2,000 validation customers. Clustering uses all 10,000 customers without the churn label; churn rates are calculated after clustering to describe the groups.

## Workflow

Run the notebooks in order:

1. [Feature analysis](feature_analysis/analyze_features.ipynb).
2. [Clustering feature selection](clustering/feature_selection.ipynb).
3. [Classification feature selection](classification/feature_selection.ipynb).

The selection notebooks save their feature lists. From the project root, install the requirements and run:

```bash
pip install -r models/requirements.txt
python models/clustering/main.py
python models/classification/main.py
```

Open each `ablation_study.ipynb` to view the saved results.

## Detailed documentation

- [Feature analysis](feature_analysis/README.md): missing values, distributions, correlations.
- [Customer segmentation](clustering/README.md): feature selection, elbow method, metrics, PCA, ablation study and customer profiles.
- [Churn prediction](classification/README.md): feature selection, class imbalance, metrics, PCA and ablation study.

## Conclusion and limitations

The experiments show that feature analysis and preprocessing are important for both clustering and churn prediction. In clustering, the unclear initial elbow motivated a broader evaluation using separation, compactness, stability, minimum cluster share and business profiles. The current K-Means candidate uses 20 selected features and standard scaling with K = 2. It identifies a small low-engagement group with a churn rate of 44.05%, but the uneven group sizes mean further comparison is needed. PCA at 95% can reduce the numerical space while keeping a similar reference Silhouette at K = 3, but it is not clearly better for business interpretation. E-Means results will be added before the final clustering choice.

In classification, the 38-feature XGBoost model gives the highest observed ROC-AUC and AP, while the 17-feature XGBoost model provides similar ROC-AUC with much fewer inputs. PCA reduces the prediction performance in the tested configurations. We therefore keep the filtered and selected original features as the main candidates and use the full feature set as an ablation baseline.

Finally, the behavioral data is generated for an academic exercise rather than collected from real bank customers. Part of the generation process uses the existing churn label to shape behavior. This is an important limit on the interpretation of the prediction scores. The experiments demonstrate the modeling workflow and compare methods under the same simulated conditions. They do not establish how well the models would perform on an independent real banking population. The code, feature lists, notebooks and saved metric files allow the experiments to be checked and repeated.

The results come from the saved V3 experiments and the earlier GitHub results (branch `main`, commit `c27d084f15de920a334a08d6f7cb7f8708388958`). No models were retrained for this documentation update.
