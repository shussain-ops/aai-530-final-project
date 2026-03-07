import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_excel("24Hour_Forecast_expanded_10000.xlsx")

data = df["Actual Load (kW)"].values.reshape(-1,1)

# -----------------------------
# Normalize data
# -----------------------------
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# -----------------------------
# Create sequences
# -----------------------------
sequence_length = 24

X = []
y = []

for i in range(sequence_length, len(data_scaled)):
    X.append(data_scaled[i-sequence_length:i])
    y.append(data_scaled[i])

X = np.array(X)
y = np.array(y)

# -----------------------------
# Train-test split
# -----------------------------
split = int(len(X)*0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# -----------------------------
# Build LSTM model
# -----------------------------
model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(X_train.shape[1],1)))
model.add(Dropout(0.2))

model.add(LSTM(64))
model.add(Dropout(0.2))

model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mae"
)

# -----------------------------
# Train model
# -----------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test,y_test)
)

# -----------------------------
# Prediction
# -----------------------------
predictions = model.predict(X_test)

predictions = scaler.inverse_transform(predictions)
y_test_actual = scaler.inverse_transform(y_test)

# -----------------------------
# Plot results
# -----------------------------
plt.figure(figsize=(10,5))

plt.plot(y_test_actual,label="Actual Load")
plt.plot(predictions,label="Predicted Load")

plt.title("LSTM HVAC Load Forecast")
plt.xlabel("Time Step")
plt.ylabel("Load (kW)")
plt.legend()

plt.show()