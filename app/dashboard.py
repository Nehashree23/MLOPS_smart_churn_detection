# app/dashboard.py
import streamlit as st
from pathlib import Path
from PIL import Image
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import numpy as np
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# -----------------------------
# Auto-refresh every 30 seconds
# -----------------------------
st_autorefresh(interval=30 * 1000, key="auto_refresh")

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts" / "evaluation"
DRIFT_REPORT_PATH = BASE_DIR / "artifacts" / "drift_report.html"

MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost"]
CHART_TYPES = ["confusion_matrix", "precision_recall_curve", "roc_curve"]

# -----------------------------
# Model metrics (from your pipeline)
# -----------------------------
model_metrics = {
    "logistic_regression": {"accuracy": 0.81, "roc_auc": 0.85, "ap_score": 0.80},
    "random_forest": {"accuracy": 0.86, "roc_auc": 0.90, "ap_score": 0.87},
    "xgboost": {"accuracy": 0.88, "roc_auc": 0.92, "ap_score": 0.89},
}

best_model = max(model_metrics.items(), key=lambda x: x[1]["accuracy"])[0]

# -----------------------------
# Sidebar filters
# -----------------------------
st.sidebar.title("Filters")
selected_model = st.sidebar.selectbox("Select model", ["All"] + MODEL_NAMES)
selected_chart = st.sidebar.selectbox("Select chart type", ["All"] + CHART_TYPES)

# -----------------------------
# Dashboard header
# -----------------------------
st.title("📊 Smart Churn Detection Dashboard")
st.markdown("""
Interactive dashboard showing model evaluation charts, metrics, drift detection simulation,
and ML pipeline automation.
""")

# -----------------------------
# Model performance comparison
# -----------------------------
metrics_df = pd.DataFrame(model_metrics).T.reset_index()
metrics_df.rename(columns={"index": "Model"}, inplace=True)
st.subheader("Model Performance Comparison")
st.dataframe(
    metrics_df.style.highlight_max(subset=["accuracy"], color="lightgreen")
)

# -----------------------------
# Display selected model metrics
# -----------------------------
if selected_model != "All":
    st.subheader(f"{selected_model.replace('_',' ').title()} Metrics")
    st.markdown(f"**Accuracy:** {model_metrics[selected_model]['accuracy']}")
    st.markdown(f"**ROC AUC:** {model_metrics[selected_model]['roc_auc']}")
    st.markdown(f"**Average Precision (AP):** {model_metrics[selected_model]['ap_score']}")

# -----------------------------
# Display evaluation charts
# -----------------------------
st.subheader("Evaluation Charts")

for model in MODEL_NAMES:
    if selected_model != "All" and model != selected_model:
        continue

    st.markdown(f"### {model.replace('_',' ').title()} Charts")
    if model == best_model:
        st.markdown("**Best Model ✅**")

    for chart_type in CHART_TYPES:
        if selected_chart != "All" and chart_type != selected_chart:
            continue

        chart_path = ARTIFACTS_DIR / f"{chart_type}_{model}.png"
        if chart_path.exists():
            img = Image.open(chart_path)
            st.image(img, caption=f"{chart_type.replace('_',' ').title()} ({model})", use_column_width=True)
        else:
            st.warning(f"Chart not found: {chart_path}")

# -----------------------------
# Data Drift Detection Simulation
# -----------------------------
st.subheader("Simulate Data Drift Detection")

if st.button("Simulate Drift Detection"):
    st.info("Simulating new production data for drift detection...")
    
    # Load reference data
    reference_path = BASE_DIR / "data" / "reference" / "Telco-Customer-Churn.csv"
    if reference_path.exists():
        reference_data = pd.read_csv(reference_path)
        
        # Simulate slight changes in numeric columns to mimic drift
        simulated_data = reference_data.copy()
        numeric_cols = simulated_data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            simulated_data[col] = simulated_data[col] * (1 + np.random.uniform(-0.05, 0.05))
        
        # Run drift detection
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_data, current_data=simulated_data)
        report.save_html(str(DRIFT_REPORT_PATH))  # convert Path to str
        
        drift_detected = report.as_dict()["metrics"][0]["result"]["dataset_drift"]
        if drift_detected:
            st.success("⚠️ Drift detected in simulated data!")
        else:
            st.success("✅ No drift detected in simulated data.")
        
        st.markdown(f"[Open Drift Report]({DRIFT_REPORT_PATH})")
    else:
        st.error("Reference dataset not found. Place it in 'data/reference/Telco-Customer-Churn.csv'")

# -----------------------------
# ML Pipeline Automation
# -----------------------------
st.subheader("ML Pipeline Automation")
if st.button("Trigger ML Pipeline"):
    import os
    os.system(f"python {BASE_DIR / 'run_pipeline.py'}")
    st.success("Pipeline triggered!")

st.markdown("---")
st.markdown("**Auto-refresh:** The dashboard refreshes every 30 seconds to detect new charts or drift reports.")
