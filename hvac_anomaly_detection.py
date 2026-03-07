import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_excel("Anamoly_Scatter_expanded_10000.xlsx")

features = df[[
    "Ambient Temp (°C)",
    "Power Consumption (kW)"
]]

# -----------------------------
# Train Isolation Forest
# -----------------------------
model = IsolationForest(
    contamination=0.05,
    random_state=42
)

df["anomaly_score"] = model.fit_predict(features)

# Convert labels
df["anomaly"] = df["anomaly_score"].apply(
    lambda x: "Anomaly" if x == -1 else "Normal"
)

# -----------------------------
# Visualization
# -----------------------------
plt.figure(figsize=(8,6))

sns.scatterplot(
    x="Ambient Temp (°C)",
    y="Power Consumption (kW)",
    hue="anomaly",
    data=df,
    palette={"Normal":"blue","Anomaly":"red"}
)

plt.title("Isolation Forest HVAC Anomaly Detection")

plt.show()

# -----------------------------
# Save results
# -----------------------------
df.to_excel("anomaly_detection_results.xlsx",index=False)

print("Anomaly detection completed")