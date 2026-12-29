# Model development

This module compares supervised churn prediction and unsupervised customer segmentation. Both tasks use `data/final/final_features.csv`. Classification uses the stored 8,000/2,000 train-test split, while clustering fits all 10,000 customers without directly using churn labels.

The [feature analysis](feature_analysis/README.md) explains the main data issues. [Classification](classification/README.md) and [clustering](clustering/README.md) describe the feature sets, evaluation methods, results and selected models.

## Training

Run the feature analysis notebook and the two feature selection notebooks before training if you want to rebuild the feature lists. The existing `selected_features.json` files are included, so you can skip these notebooks when using the supplied configuration.

From the project root:

```bash
python models/clustering/main.py
python models/classification/tune.py
python models/classification/main.py
```

The scripts save result JSON files, plots and fitted checkpoints. Each model directory contains `best_model.joblib`, which is used by the deployment service. A checkpoint stores the original feature list, fitted preprocessing, optional PCA and trained model or centroids. The training scripts reuse completed checkpoints when the run ID matches. The run ID depends on the input data, feature lists, training code, tuning settings and library versions. If these change, back up the corresponding `checkpoints/` directory before training again.

## Inference

Use the saved checkpoints to score a CSV containing the required original model features. The script applies the fitted preprocessing and PCA if present. No target label is required. The supplied feature table can be used to check the workflow.

```bash
python models/inference.py --checkpoint models/classification/best_model.joblib --input data/final/final_features.csv --output predictions_churn.csv
python models/inference.py --checkpoint models/clustering/best_model.joblib --input data/final/final_features.csv --output predictions_clusters.csv
```

The first command writes `churn_prediction` and `churn_probability`, and the second writes `cluster`. Both preserve `customer_id` when it is present. The classification probability here is the raw output of the model trained with balanced weights; Customer Intelligence and deployment also apply a prior-probability adjustment for value analysis. See their READMEs for details.
