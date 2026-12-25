# Data Engineering

This part generates customer behavior, cleans the detailed tables, combines them with the Kaggle data and checks data quality.

- `generate_synthetic.py`: generates raw customer profile, monthly behavior and complaint records.
- `cleaning_utils.py`: shared cleaning and aggregation functions.
- `clean_and_merge.py`: creates cleaned tables and `data/final/final_merged.csv`.
- `build_features.py`: creates `data/final/final_features.csv`, the input of all models.
- `validate_data.py`: checks data rules, realism and predictive signals.

Run from the project root:

```bash
python data_engineering/generate_synthetic.py
python data_engineering/clean_and_merge.py
python data_engineering/build_features.py
python data_engineering/validate_data.py
```

The generated CSV files are already included. See [Data](../data/README.md).
