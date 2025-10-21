# src/pre.py
import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ---------------------------
# Fix paths for artifacts
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # points to src/
SCALER_PATH = os.path.join(BASE_DIR, "../model/scaler.pkl")
OHE_PATH = os.path.join(BASE_DIR, "../model/ohe.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "../model/model_features.pkl")

# Load artifacts
try:
    scaler = joblib.load(SCALER_PATH)
except FileNotFoundError:
    scaler = None
    print(f"Scaler not found at {SCALER_PATH}")

try:
    ohe = joblib.load(OHE_PATH)
except FileNotFoundError:
    ohe = None
    print(f"OHE not found at {OHE_PATH}")

try:
    model_features = joblib.load(FEATURES_PATH)
except FileNotFoundError:
    model_features = None
    print(f"Model features not found at {FEATURES_PATH}")

# ---------------------------
# Preprocessing function
# ---------------------------
def preprocess_for_prediction(df, scaler=scaler, ohe=ohe, model_features=model_features):
    df = df.copy()

    # Example: encode binary categorical columns
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})

    # Example: encode gender
    if 'gender' in df.columns:
        df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

    # Example: fill missing numeric
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Example: scale numeric
    if scaler:
        df[numeric_cols] = scaler.transform(df[numeric_cols])

    # Example: one-hot encode categorical
    categorical_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                        'Contract', 'PaymentMethod']
    if ohe:
        encoded = ohe.transform(df[categorical_cols])
        encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(categorical_cols))
        df = pd.concat([df.drop(columns=categorical_cols), encoded_df], axis=1)

    # Align columns with training
    if model_features is not None:
        for col in model_features:
            if col not in df.columns:
                df[col] = 0  # fill missing columns with 0
        df = df[model_features]

    return df
