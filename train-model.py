import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, silhouette_score
from sklearn.cluster import KMeans
from pathlib import Path

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
DB_PATH = OUTPUT_DIR / "hotel_data.db"

# 1. Load joined data directly from SQLite using SQL
conn = sqlite3.connect(DB_PATH)
query = """
    SELECT b.hotel_id, h.hotel_name, b.arrival_date, b.is_canceled,
           b.lead_time, b.total_nights, b.total_guests, b.adr,
           b.market_segment, b.deposit_type, b.customer_type,
           b.total_of_special_requests, b.previous_cancellations,
           w.temp_max, w.precipitation, w.wind_max
    FROM bookings b
    JOIN hotels h ON b.hotel_id = h.hotel_id
    LEFT JOIN weather w ON b.hotel_id = w.hotel_id AND b.arrival_date = w.date;
"""
df = pd.read_sql_query(query, conn)
conn.close()

# Fill any rare missing weather values after join
df[["temp_max", "precipitation", "wind_max"]] = df[["temp_max", "precipitation", "wind_max"]].fillna(0)

# ==============================================================================
# TASK 1: CLASSIFICATION — Predict is_canceled (0 or 1)
# ==============================================================================
print("\n========== TASK 1: CANCELLATION CLASSIFICATION ==========")

# Data Leakage Check:
# - We already dropped `reservation_status` and `reservation_status_date` in SQLite.
# - We split train/test BEFORE any scaling or encoding using sklearn Pipeline.
num_features = [
    "lead_time", "total_nights", "total_guests", "adr",
    "total_of_special_requests", "previous_cancellations",
    "temp_max", "precipitation", "wind_max",
]
cat_features = ["hotel_name", "market_segment", "deposit_type", "customer_type"]

X = df[num_features + cat_features]
y = df["is_canceled"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
])

# Baseline: Majority Class
baseline_clf = DummyClassifier(strategy="most_frequent")
baseline_clf.fit(X_train, y_train)
y_base = baseline_clf.predict(X_test)
print(f"Baseline (Majority Class) | Accuracy: {accuracy_score(y_test, y_base):.4f} | F1: {f1_score(y_test, y_base):.4f}")

# Model 1: Logistic Regression
lr_pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
lr_pipe.fit(X_train, y_train)
y_lr = lr_pipe.predict(X_test)
print(f"Logistic Regression       | Accuracy: {accuracy_score(y_test, y_lr):.4f} | F1: {f1_score(y_test, y_lr):.4f}")

# Model 2: Random Forest Classifier
rf_pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)),
])
rf_pipe.fit(X_train, y_train)
y_rf = rf_pipe.predict(X_test)
print(f"Random Forest             | Accuracy: {accuracy_score(y_test, y_rf):.4f} | F1: {f1_score(y_test, y_rf):.4f}")

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_rf, target_names=["Not Canceled", "Canceled"]))

# Save the best model for Streamlit
joblib.dump(rf_pipe, OUTPUT_DIR /"cancellation_model.joblib")
print("Saved cancellation_model.joblib")

# ==============================================================================
# TASK 2: CLUSTERING — Segment Guest Profiles (K-Means)
# ==============================================================================
print("\n========== TASK 2: GUEST CLUSTERING (K-MEANS) ==========")

cluster_features = ["lead_time", "total_nights", "total_guests", "adr", "total_of_special_requests"]
X_cluster = df[cluster_features].copy()

scaler_c = StandardScaler()
X_cluster_scaled = scaler_c.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_cluster_scaled)

# Evaluate on a sample of 10,000 rows so Silhouette Score runs fast
rng = np.random.RandomState(42)
sample_idx = rng.choice(len(X_cluster_scaled), size=min(10000, len(X_cluster_scaled)), replace=False)

km_sil = silhouette_score(X_cluster_scaled[sample_idx], df["cluster"].values[sample_idx])
random_labels = rng.randint(0, 3, size=len(sample_idx))
rand_sil = silhouette_score(X_cluster_scaled[sample_idx], random_labels)

print(f"Random Clusters Silhouette Score (Baseline): {rand_sil:.4f}")
print(f"K-Means (k=3) Silhouette Score:              {km_sil:.4f}")

print("\nCluster Profiles (Averages):")
summary = df.groupby("cluster")[cluster_features + ["is_canceled"]].mean().round(2)
summary["count"] = df.groupby("cluster").size()
print(summary)

# Save clustering artifacts & summary
joblib.dump(scaler_c, OUTPUT_DIR / "cluster_scaler.joblib")
joblib.dump(kmeans, OUTPUT_DIR / "kmeans_model.joblib")
summary.to_csv(OUTPUT_DIR / "cluster_summary.csv")
print("Saved kmeans_model.joblib, cluster_scaler.joblib, and cluster_summary.csv")