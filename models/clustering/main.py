import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_data
from preprocessing import preprocess
from model import train_emeans, train_kmeans
from evaluation import evaluate
from visualization import visualize


OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "customer_segments.csv"

df = load_data("customer_master_clean.csv")
print(f"Loaded customer master: {len(df):,} rows x {df.shape[1]} columns")
processed_data = preprocess(df)

emeans_centroids, emeans_labels = train_emeans(processed_data, k=8)
emeans_metrics = evaluate(processed_data, emeans_centroids, emeans_labels)
print("E-Means metrics:", emeans_metrics)
visualize(processed_data, emeans_labels)

kmeans_centroids, kmeans_labels = train_kmeans(processed_data, k=8)
kmeans_metrics = evaluate(processed_data, kmeans_centroids, kmeans_labels)
print("K-Means metrics:", kmeans_metrics)
visualize(processed_data, kmeans_labels)

segments = df[["customer_id"]].copy()
segments["emeans_cluster"] = emeans_labels
segments["kmeans_cluster"] = kmeans_labels
segments.to_csv(OUTPUT_PATH, index=False)
print(f"Saved customer segments to {OUTPUT_PATH}")
