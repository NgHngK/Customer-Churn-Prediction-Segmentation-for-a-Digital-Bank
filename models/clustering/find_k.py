from preprocessing import preprocess
from model import train_emeans, train_kmeans
from evaluation import evaluate, find_best_k, find_elbow
from visualization import visualize, plot_metrics

import pandas as pd

df = pd.read_csv('Dataset/Bank Customer Churn Prediction.csv')
print(df)

processed_data = preprocess(df)

em_k, em_results = find_best_k(processed_data, train_emeans)
km_k, km_results = find_best_k(processed_data, train_kmeans)

print("E-Means optimal k:", em_k)
print("K-Means optimal k:", km_k)

print(em_results)
print(km_results)

#plot_metrics(em_results, km_results)

em_elbow = find_elbow(em_results)
km_elbow = find_elbow(km_results)

print("E-Means elbow:", em_elbow)
print("K-Means elbow:", km_elbow)
