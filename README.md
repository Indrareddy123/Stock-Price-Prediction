# Stock-Price-Prediction
# -----------------------------
# 1. Import libraries
# -----------------------------
import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, SimpleRNN, GRU

# -----------------------------
# 2. Download stock data
# -----------------------------
ticker_symbol = 'TSLA'  # Tesla
stock_data = yf.download(ticker_symbol, start='2020-01-01', end='2025-10-29')
print(stock_data.head())

# Use only 'Close' price
data = stock_data['Close'].values.reshape(-1,1)

# -----------------------------
# 3. Scale data
# -----------------------------
scaler = MinMaxScaler(feature_range=(0,1))
data_scaled = scaler.fit_transform(data)

# -----------------------------
# 4. Create sequences
# -----------------------------
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i])
    return np.array(X), np.array(y)

seq_length = 20
X, y = create_sequences(data_scaled, seq_length)

# -----------------------------
# 5. Train/Test Split
# -----------------------------
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Reshape input data for RNNs (samples, timesteps, features)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))


# -----------------------------
# 6. Build Model Function
# -----------------------------
def build_model(model_type='LSTM', input_shape=(seq_length,1)):
    model = Sequential()
    if model_type=='LSTM':
        model.add(LSTM(50, return_sequences=False, input_shape=input_shape))
    elif model_type=='RNN':
        model.add(SimpleRNN(50, return_sequences=False, input_shape=input_shape))
    elif model_type=='GRU':
        model.add(GRU(50, return_sequences=False, input_shape=input_shape))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# -----------------------------
# 7. Train & Predict
# -----------------------------
models = ['LSTM','RNN','GRU']
predictions = {}

for m in models:
    print(f"Training {m}...")
    model = build_model(m)
    print("Shape of X_train before fitting:", X_train.shape) # Debugging print statement
    model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)
    y_pred = model.predict(X_test)
    y_pred_inv = scaler.inverse_transform(y_pred)
    predictions[m] = y_pred_inv

# -----------------------------
# 8. Inverse scale actual values
# -----------------------------
y_test_inv = scaler.inverse_transform(y_test)

# -----------------------------
# 9. Plot results
# -----------------------------
plt.figure(figsize=(14,7))
plt.plot(y_test_inv, color='blue', label='Actual Closing Price')

for m in models:
    plt.plot(predictions[m], label=f'{m} Predicted Price')

plt.title('Tesla Stock Price Prediction')
plt.xlabel('Days')
plt.ylabel('Price')
plt.legend()
plt.show()
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

for m in models:
    y_pred_inv = predictions[m]

    rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
    mae = mean_absolute_error(y_test_inv, y_pred_inv)
    r2 = r2_score(y_test_inv, y_pred_inv)

    print(f"{m} Performance:")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R² Score: {r2:.2f}\n")
