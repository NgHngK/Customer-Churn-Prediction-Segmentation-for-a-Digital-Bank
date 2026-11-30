from preprocessing import preprocess
from model import train_emeans, train_kmeans
from evaluation import evaluate
from visualization import visualize

import pandas as pd

df = pd.read_csv('Dataset/Bank Customer Churn Prediction.csv')
print(df)

processed_data = preprocess(df)

centroids, labels = train_emeans(processed_data, k=8)

evaluate(processed_data, centroids, labels)

visualize(processed_data, labels)

df['cluster'] = labels
#df.to_csv('results.csv', index=False)

processed_data = preprocess(df)

centroids, labels = train_kmeans(processed_data, k=8)

evaluate(processed_data, centroids, labels)

visualize(processed_data, labels)

df['cluster'] = labels
#df.to_csv('results.csv', index=False)