import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import os
import sys
import decimal

# -------------------------------
# Resolve base directories safely
# -------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REFERENCE_FOLDER = os.path.join(BASE_DIR, "data", "reference")
REFERENCE_FILE = "Telco-Customer-Churn.csv"
REFERENCE_DATA_PATH = os.path.join(REFERENCE_FOLDER, REFERENCE_FILE)
DRIFT_REPORT_PATH = os.path.join(BASE_DIR, "drift_report.html")
LAST_PROCESSED_PATH = os.path.join(BASE_DIR, "last_processed.txt")

MIN_NEW_POINTS = 10  # Minimum number of new samples for drift check

# Debug log to confirm correct path
print(f"[DEBUG] Looking for reference data at: {REFERENCE_DATA_PATH}")

# -------------------------------
# Helper functions
# -------------------------------
def get_last_processed_date():
    if not os.path.exists(LAST_PROCESSED_PATH):
        return None
    with open(LAST_PROCESSED_PATH, "r") as f:
        return f.read().strip()

def set_last_processed_date(date_str):
    with open(LAST_PROCESSED_PATH, "w") as f:
        f.write(date_str)

def convert_decimal_to_float(val):
    if isinstance(val, decimal.Decimal):
        return int(val) if val % 1 == 0 else float(val)
    return val

# -------------------------------
# Load reference data
# -------------------------------
def load_reference_data():
    if not os.path.exists(REFERENCE_DATA_PATH):
        print(f"[ERROR] Reference CSV not found at {REFERENCE_DATA_PATH}")
        print("Please place 'Telco-Customer-Churn.csv' inside data/reference/ to enable drift detection.")
        return None
    return pd.read_csv(REFERENCE_DATA_PATH)

# -------------------------------
# Mock function - replace with your production DB or data fetch
# -------------------------------
def get_all_production_data():
    # Example structure — replace this with your DB query or API call
    # Must return list of dicts with keys: ['CustomerID', 'PredictionDate', 'probability', ...features...]
    return []

# -------------------------------
# Load new production data
# -------------------------------
def load_new_production_data():
    items = get_all_production_data()
    if not items:
        return pd.DataFrame(), None

    items_df = pd.DataFrame(items)
    last_date = get_last_processed_date()
    if last_date:
        new_items_df = items_df[items_df["PredictionDate"] > last_date]
    else:
        new_items_df = items_df

    if new_items_df.empty or len(new_items_df) < MIN_NEW_POINTS:
        return pd.DataFrame(), None

    ignore_cols = {"CustomerID", "PredictionDate", "probability"}
    prod_df = new_items_df[[col for col in new_items_df.columns if col not in ignore_cols]]
    prod_df = prod_df.applymap(convert_decimal_to_float)

    ref_df = pd.read_csv(REFERENCE_DATA_PATH)
    for col in prod_df.columns:
        if col in ref_df.columns:
            try:
                prod_df[col] = prod_df[col].astype(ref_df[col].dtype)
            except Exception:
                pass

    latest_date = new_items_df["PredictionDate"].max()
    return prod_df, latest_date

# -------------------------------
# Run Drift Detection
# -------------------------------
def run_drift_detection():
    ref = load_reference_data()
    if ref is None:
        print("[INFO] Reference data missing — skipping drift detection.")
        return False

    prod, latest_date = load_new_production_data()
    if prod is None or prod.empty:
        print("[INFO] Not enough new production data for drift detection.")
        return False

    common_cols = [col for col in ref.columns if col in prod.columns]
    ref, prod = ref[common_cols], prod[common_cols]

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=prod)
    report.save_html(DRIFT_REPORT_PATH)

    drift = report.as_dict()["metrics"][0]["result"]["dataset_drift"]
    print(f"[RESULT] Data Drift Detected: {drift}")

    if latest_date:
        set_last_processed_date(latest_date)

    return drift

# -------------------------------
# Main Entry Point
# -------------------------------
if __name__ == "__main__":
    drift = run_drift_detection()
    if drift:
        print("[ALERT] Drift detected! Triggering retraining pipeline...")
        os.system("python run_pipeline.py")
    else:
        print("[INFO] No drift detected.")
