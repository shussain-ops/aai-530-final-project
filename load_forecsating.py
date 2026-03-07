import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def create_sequences(data, seq_length):
    """Converts time-series data into overlapping sequences for LSTM input."""
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i + seq_length)])
        ys.append(data[i + seq_length])
    return np.array(xs), np.array(ys)

def train_forecasting_model(filepath='hvac_telemetry.csv'):
    """Trains an LSTM on historical power loads."""
    df = pd.read_csv(filepath)
    power_data = df[['hvac_power_kw']].values
    
    # Neural networks perform best with normalized data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(power_data)
    
    # Use 72 hours (288 15-min intervals) to predict the next step
    seq_length = 288
    X, y = create_sequences(scaled_data, seq_length)
    
    # Split into train and test sets
    train_size = int(len(X) * 0.8)
    X_train, y_train = X[:train_size], y[:train_size]
    X_test, y_test = X[train_size:], y[train_size:]
    
    # Build LSTM Model as described in report
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_absolute_error')
    print("Training LSTM Model... This may take a moment.")
    
    # Train the model (using 5 epochs for demonstration speed)
    model.fit(X_train, y_train, epochs=5, batch_size=64, validation_data=(X_test, y_test))
    print("Model training complete.")
    
    return model, scaler

if __name__ == "__main__":
    try:
        model, scaler = train_forecasting_model()
    except FileNotFoundError:
        print("Please run data_generator.py first.")
    except ImportError:
         print("TensorFlow is required for this script. Install via: pip install tensorflow")