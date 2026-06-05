import os
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# ======================================
# PATH CONFIGURATION
# ======================================
# Hardcoded base directory matching your exact folder structure
BASE_DIR = r"C:\Users\dharm\Desktop\DBSCAN"

DATA_PATH = os.path.join(BASE_DIR, "data", "diabetes.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "dbscan.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

# ======================================
# LOAD DATA
# ======================================
# Reading the diabetes dataset using the confirmed path
df = pd.read_csv(DATA_PATH)

# ======================================
# PREPARE FEATURES FOR CLUSTERING
# ======================================
# Since DBSCAN is unsupervised, we drop the "Outcome" target column.
if "Outcome" in df.columns:
    X = df.drop("Outcome", axis=1)
else:
    X = df.copy()

# ======================================
# SCALING (Crucial for DBSCAN)
# ======================================
# DBSCAN relies entirely on distance metrics (Euclidean distance).
# Unscaled features with large ranges will completely dominate the model.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ======================================
# DBSCAN MODEL CONFIGURATION
# ======================================
# eps: Max distance between two samples to be considered neighbors
# min_samples: Min number of samples in a neighborhood to form a core point
model = DBSCAN(
    eps=1.5, 
    min_samples=5
)

# ======================================
# TRAIN / FIT CLUSTERS
# ======================================
# DBSCAN learns the cluster assignments directly on this data.
model.fit(X_scaled)

# ======================================
# SAVE MODEL & SCALER
# ======================================
# Save the trained model and the scaler to your models/ folder using absolute paths
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("DBSCAN Model and Scaler Saved Successfully!")
print(f"Number of clusters found (excluding noise): {len(set(model.labels_)) - (1 if -1 in model.labels_ else 0)}")
print(f"Number of noise points identified: {list(model.labels_).count(-1)}")