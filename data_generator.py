import pandas as pd
import numpy as np

def generate_telemetry_data(days=30):
    """Simulates HVAC telemetry data with diurnal patterns and noise."""
    np.random.seed(42)
    
    # 15-minute intervals
    timestamps = pd.date_range(start="2024-01-01", periods=days * 24 * 4, freq="15min")
    df = pd.DataFrame({'timestamp': timestamps})
    
    # Simulate ambient temperature with a daily curve
    hour_of_day = df['timestamp'].dt.hour
    df['ambient_temp_c'] = 20 + 8 * np.sin((hour_of_day - 6) * (2 * np.pi / 24)) + np.random.normal(0, 1, len(df))
    
    # Power consumption correlates strongly with temperature (cooling load)
    df['hvac_power_kw'] = df['ambient_temp_c'] * 4.5 + np.random.normal(0, 5, len(df)) + 50
    
    # Inject synthetic anomalies (e.g., system spikes or sensor drops)
    anomaly_indices = np.random.choice(df.index, size=int(len(df) * 0.02), replace=False)
    df.loc[anomaly_indices, 'hvac_power_kw'] = df.loc[anomaly_indices, 'hvac_power_kw'] * np.random.uniform(1.5, 2.5)
    
    df.to_csv('hvac_telemetry.csv', index=False)
    print(f"Generated {len(df)} rows of telemetry data saved to 'hvac_telemetry.csv'.")

if __name__ == "__main__":
    generate_telemetry_data()