# CELL 1: Import required libraries

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


# CELL 2: Generate sample time-series data

time = np.arange(0, 100, 0.1)

data = np.sin(time)

plt.figure(figsize=(12, 4))
plt.plot(time, data)
plt.title("Sample Sine Wave Time-Series Data")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()


# CELL 3: Create sequences for LSTM

sequence_length = 20

X = []
y = []

for i in range(len(data) - sequence_length):

    X.append(data[i:i + sequence_length])

    y.append(data[i + sequence_length])

X = np.array(X)
y = np.array(y)

# LSTM requires 3D input:
# (samples, time steps, features)

X = X.reshape(X.shape[0], X.shape[1], 1)

print("X shape:", X.shape)
print("y shape:", y.shape)


# CELL 4: Split data into training and testing sets

split = int(0.8 * len(X))

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# CELL 5: Build LSTM model

model = Sequential([

    # First LSTM layer
    LSTM(
        50,
        activation='tanh',
        return_sequences=True,
        input_shape=(sequence_length, 1)
    ),

    # Dropout to reduce overfitting
    Dropout(0.2),

    # Second LSTM layer
    LSTM(50),

    # Output layer predicts one value
    Dense(1)
])

model.summary()


# CELL 6: Compile the model

model.compile(
    optimizer='adam',
    loss='mean_squared_error',
    metrics=['mae']
)


# CELL 7: Train the model

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test),
    shuffle=False
)


# CELL 8: Plot training and validation loss

plt.figure(figsize=(8, 4))

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title("LSTM Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.show()


# CELL 9: Make predictions

y_pred = model.predict(X_test)


# CELL 10: Evaluate the model

mse = np.mean((y_test - y_pred.flatten()) ** 2)

mae = np.mean(np.abs(y_test - y_pred.flatten()))

print("Mean Squared Error (MSE):", mse)
print("Mean Absolute Error (MAE):", mae)


# CELL 11: Plot actual vs predicted values

plt.figure(figsize=(12, 5))

plt.plot(y_test, label='Actual Values')
plt.plot(y_pred, label='Predicted Values')

plt.title("Actual vs Predicted Time-Series Values")
plt.xlabel("Time Steps")
plt.ylabel("Value")

plt.legend()
plt.show()


# CELL 12: Predict the next future value

last_sequence = data[-sequence_length:]

last_sequence = last_sequence.reshape(
    1, sequence_length, 1
)

future_prediction = model.predict(last_sequence)

print("Predicted Next Value:", future_prediction[0][0])
