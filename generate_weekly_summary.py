import pandas as pd
import numpy as np

np.random.seed(42)

records = 10000

dates = pd.date_range(
    start="2025-01-01",
    periods=records,
    freq="H"
)

temperature = 20 + 10*np.sin(np.linspace(0,30,records)) + np.random.normal(0,1.5,records)

power = 150 + 4*temperature + np.random.normal(0,10,records)

df = pd.DataFrame({
    "Day": dates.strftime("%A %Y-%m-%d"),
    "Avg Temperature (°C)": temperature,
    "Total Power (kW)": power
})

df.to_excel(
    "Weekly_Summary_expanded_10000.xlsx",
    index=False
)

print("Weekly summary dataset created")