import pandas as pd
import numpy as np

# Number of sample rows
n_samples = 20

# Generate sample data
data = {
    "customerID": [f"CUST{1000+i}" for i in range(n_samples)],
    "gender": np.random.choice(["Male", "Female"], n_samples),
    "SeniorCitizen": np.random.choice([0, 1], n_samples),
    "Partner": np.random.choice(["Yes", "No"], n_samples),
    "Dependents": np.random.choice(["Yes", "No"], n_samples),
    "tenure": np.random.randint(0, 72, n_samples),
    "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], n_samples),
    "PaperlessBilling": np.random.choice(["Yes", "No"], n_samples),
    "PaymentMethod": np.random.choice([
        "Electronic check", "Mailed check", 
        "Bank transfer (automatic)", "Credit card (automatic)"], n_samples),
    "MonthlyCharges": np.round(np.random.uniform(20, 120, n_samples), 2),
    "TotalCharges": np.round(np.random.uniform(20, 8000, n_samples), 2),
    "PhoneService": np.random.choice(["Yes", "No"], n_samples),
    "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], n_samples),
    "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n_samples),
    "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "TechSupport": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], n_samples),
    # 'Churn' is optional, only for reference or testing
    "Churn": np.random.choice(["Yes", "No"], n_samples)
}

# Create DataFrame
df = pd.DataFrame(data)

# Save CSV
csv_path = "sample_churn_data.csv"
df.to_csv(csv_path, index=False)
print(f"Sample CSV generated: {csv_path}")
