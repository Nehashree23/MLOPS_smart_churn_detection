# src/train_model.py
import pandas as pd
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import os

# -----------------------------
# Paths
# -----------------------------
DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/train_data.csv"))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../model"))
os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(DATA_PATH)
target_col = "Churn"

# Drop ID if exists
drop_cols = [target_col]
if "customerID" in df.columns:
    drop_cols.append("customerID")

X = df.drop(columns=drop_cols)
y = df[target_col].apply(lambda x: 1 if x == "Yes" else 0)

# -----------------------------
# Identify numeric and categorical columns
# -----------------------------
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

# -----------------------------
# Preprocessing
# -----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
    ]
)

# -----------------------------
# Build pipeline
# -----------------------------
model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# -----------------------------
# Train model
# -----------------------------
model_pipeline.fit(X, y)

# -----------------------------
# Save artifacts
# -----------------------------
# 1. Save scaler and encoder separately
scaler = model_pipeline.named_steps["preprocessor"].named_transformers_["num"]
encoder = model_pipeline.named_steps["preprocessor"].named_transformers_["cat"]

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(encoder, os.path.join(MODEL_DIR, "encoder.pkl"))

# 2. Save feature names after one-hot encoding
encoded_cols = encoder.get_feature_names_out(categorical_cols)
all_features = np.concatenate([numeric_cols, encoded_cols])
joblib.dump(all_features, os.path.join(MODEL_DIR, "model_features.pkl"))

# 3. Save full pipeline
joblib.dump(model_pipeline, os.path.join(MODEL_DIR, "best_model.pkl"))

print("Training complete. Artifacts saved in:", MODEL_DIR)
