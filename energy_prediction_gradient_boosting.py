import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------
# Load dataset
# -----------------------------

df = pd.read_excel("Weekly_Summary_expanded_10000.xlsx")

# -----------------------------
# Feature selection
# -----------------------------

X = df[["Avg Temperature (°C)"]]
y = df["Total Power (kW)"]

# -----------------------------
# Train test split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Gradient Boosting model
# -----------------------------

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3
)

model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------

predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Performance")
print("MAE:", mae)
print("R2 Score:", r2)

# -----------------------------
# Visualization
# -----------------------------

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=y_test,
    y=predictions
)

plt.xlabel("Actual Power (kW)")
plt.ylabel("Predicted Power (kW)")
plt.title("Gradient Boosting Energy Prediction")

plt.show()

# -----------------------------
# Save predictions
# -----------------------------

results = pd.DataFrame({
    "Actual Power": y_test,
    "Predicted Power": predictions
})

results.to_excel("energy_prediction_results.xlsx", index=False)

print("Prediction results saved")