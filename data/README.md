# Data

The project uses the original Kaggle data and generated customer behavior. The observation period is 2025. The future churn period is an assumption of the simulation, not an observed date in Kaggle.

| Folder | Contents |
| --- | --- |
| `kaggle/` | Original bank customer data |
| `synthetic_raw/` | Generated profile, monthly behavior and complaints |
| `cleaned/` | Cleaned customer profile, monthly behavior and complaint tables |
| `final/` | Merged and engineered customer data |

The [final merged data](final/final_merged.csv) contains 10,000 customers and 46 columns. The [final feature data](final/final_features.csv) contains 10,000 customers and 61 columns and is the input for modeling. The original churn label is kept. Generated behavior is partly conditioned on churn, so the model scores describe a simulation rather than real-world predictive performance.
