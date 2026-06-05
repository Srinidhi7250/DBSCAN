import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# ======================================
# PAGE CONFIG
# ======================================
st.set_page_config(
    page_title="Diabetes Clustering (DBSCAN)",
    page_icon="🩺",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================
def load_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )
    except FileNotFoundError:
        pass  # Gracefully skip if style.css doesn't exist yet

load_css("style.css")

# ======================================
# LOAD DATA (DIABETES DATASET)
# ======================================
df = pd.read_csv("data/diabetes.csv")

# ======================================
# PREPARE FEATURES
# ======================================
# Drop target variable if it exists for pure unsupervised analysis
if "Outcome" in df.columns:
    X = df.drop("Outcome", axis=1)
else:
    X = df.copy()

# ======================================
# LOAD MODEL & SCALER
# ======================================
model = joblib.load("models/dbscan.pkl")
scaler = joblib.load("models/scaler.pkl")

# Scale features for analysis metrics
X_scaled = scaler.transform(X)

# Get Cluster Labels (-1 denotes Noise points)
labels = model.labels_
n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
n_noise_ = list(labels).count(-1)

# Add Cluster designations to df for data display/plots
df_clustered = df.copy()
df_clustered["Cluster"] = labels

# ======================================
# EVALUATION METRICS (Clustering Quality)
# ======================================
# Silhouette score calculation (only valid if we have more than 1 cluster)
if n_clusters_ > 1:
    sil_score = silhouette_score(X_scaled, labels)
else:
    sil_score = 0.0

# ======================================
# HEADER
# ======================================
st.markdown("""
<div class="main-header">
<h1>🩺 Diabetes Clustering Dashboard</h1>
<p>DBSCAN Density-Based Clustering on Kaggle Diabetes Dataset</p>
</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR MODEL INFO
# ======================================
st.sidebar.title("⚙️ Model Info")
st.sidebar.write("Using Pretrained DBSCAN Model")
st.sidebar.write(f"**Eps:** {model.eps}")
st.sidebar.write(f"**Min Samples:** {model.min_samples}")

# ======================================
# SIDEBAR USER INPUT & PREDICTION
# ======================================
st.sidebar.title("📊 Allocate New Patient")

feature_inputs = []
for col in X.columns:
    value = st.sidebar.slider(
        col,
        float(df[col].min()),
        float(df[col].max()),
        float(df[col].mean())
    )
    feature_inputs.append(value)

# DBSCAN Cluster Mapping Logic for new points via Core Sample Proximity
if st.sidebar.button("Find Patient Cluster"):
    input_data = np.array([feature_inputs])
    input_scaled = scaler.transform(input_data)
    
    # Core sample indices and components identified during training
    core_indices = model.core_sample_indices_
    
    if len(core_indices) > 0:
        core_samples = X_scaled[core_indices]
        core_labels = labels[core_indices]
        
        # Find closest core sample point to determine the patient's group
        distances = np.linalg.norm(core_samples - input_scaled, axis=1)
        closest_index = np.argmin(distances)
        min_distance = distances[closest_index]
        
        # If a point is too far out from any core cluster structure, label it Noise (-1)
        if min_distance > model.eps:
            assigned_cluster = -1
        else:
            assigned_cluster = core_labels[closest_index]
    else:
        assigned_cluster = -1

    cluster_text = "Noise / Outlier" if assigned_cluster == -1 else f"Cluster {assigned_cluster}"
    
    st.sidebar.markdown(
        f"""
        <div class="prediction-box">
        Assigned Patient Group
        <br><br>
        <h1>{cluster_text}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

# ======================================
# DASHBOARD OVERVIEW SECTION
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📊 Cluster Summary Metrics")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Patients", df.shape[0])
c2.metric("Clusters Detected", n_clusters_)
c3.metric("Outliers / Noise Detected", n_noise_)
c4.metric("Silhouette Score", f"{sil_score:.3f}")
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# DATA PREVIEW
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📋 Dataset Preview (With Cluster Allocations)")
st.dataframe(df_clustered.head(10))
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# HEATMAP
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("🔥 Feature Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(X.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# CLUSTER DISTRIBUTION PIPELINE
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📈 Patient Count per Cluster")
fig, ax = plt.subplots(figsize=(8, 4))
sns.countplot(x=df_clustered["Cluster"], palette="viridis", ax=ax)
ax.set_xlabel("Cluster ID (-1 = Noise)")
ax.set_ylabel("Patient Count")
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# 2D PCA CLUSTER VISUALIZATION
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📉 2D PCA Projection of Clusters")

# Reduce dimensions down to 2 components for layout plotting
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="plasma", alpha=0.7)
legend1 = ax.legend(*scatter.legend_elements(), title="Clusters")
ax.add_artist(legend1)
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")

st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)