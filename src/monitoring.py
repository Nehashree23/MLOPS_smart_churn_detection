from evidently.dashboard import Dashboard
from evidently.dashboard.tabs import DataDriftTab
import pandas as pd

def generate_data_drift_dashboard(train_df, test_df, output_html="dashboards/data_drift.html"):
    dashboard = Dashboard(tabs=[DataDriftTab()])
    dashboard.calculate(train_df, test_df)
    dashboard.save(output_html)
