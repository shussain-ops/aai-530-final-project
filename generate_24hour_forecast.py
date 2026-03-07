import pandas as pd
import numpy as np

np.random.seed(42)

records = 10000

time_index = pd.date_range(
    start="2026-01-01",
    periods=records,
    freq="min"
)

base_load = 120 + 40*np.sin(np.linspace(0,50,records))

noise = np.random.normal(0,5,records)

actual_load = base_load + noise

forecast_load = base_load + np.random.normal(0,3,records)

df = pd.DataFrame({
    "Time": time_index,
    "Actual Load (kW)": actual_load,
    "LSTM Forecast (kW)": forecast_load
})

df.to_excel(
    "24Hour_Forecast_expanded_10000.xlsx",
    index=False
)

print("Forecast dataset created")