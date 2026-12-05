import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess(df):
    features = ['credit_score', 'tenure', 'balance', 'products_number', 'estimated_salary', 'credit_card', 'active_member']

    selected_data = df[features]
    scaler = StandardScaler()

    processed_data = scaler.fit_transform(selected_data)
    processed_data = processed_data.astype(np.float32)

    return processed_data