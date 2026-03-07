import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

def detect_anomalies(filepath='hvac_telemetry.csv'):
    """Trains an Isolation Forest to detect multivariate outliers."""
    # Load data
    df = pd.read_csv(filepath)
    features = ['ambient_temp_c', 'hvac_power_kw']
    X = df[features]
    
    # Initialize Isolation Forest (2% contamination based on report specs)
    model = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
    
    # Fit model and predict (-1 for anomalies, 1 for normal)
    df['anomaly'] = model.fit_predict(X)
    df['anomaly_score'] = model.decision_function(X)
    
    # Separate normal vs anomalous data for review
    anomalies = df[df['anomaly'] == -1]
    print(f"Detected {len(anomalies)} anomalies out of {len(df)} observations.")
    
    return df

if __name__ == "__main__":
    # Ensure data exists first
    try:
        results_df = detect_anomalies()
    except FileNotFoundError:
        print("Please run data_generator.py first to create the dataset.")