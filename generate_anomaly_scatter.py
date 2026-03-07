import pandas as pd
import numpy as np

np.random.seed(42)

records = 10000

temperature = np.random.normal(24,4,records)

power = 80 + 3*temperature + np.random.normal(0,5,records)

anomaly_type = []

for i in range(records):

    if np.random.rand() < 0.05:
        anomaly_type.append("High Load Anomaly")
        power[i] = power[i] + np.random.uniform(20,40)

    elif np.random.rand() < 0.05:
        anomaly_type.append("Low Efficiency")
        power[i] = power[i] - np.random.uniform(15,25)

    else:
        anomaly_type.append("Normal")

df = pd.DataFrame({
    "Ambient Temp (°C)": temperature,
    "Power Consumption (kW)": power,
    "Anomaly Type": anomaly_type
})

df.to_excel(
    "Anamoly_Scatter_expanded_10000.xlsx",
    index=False
)

print("Anomaly dataset created")