# CELL 1: Import required libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# CELL 2: Load Iris dataset

iris = load_iris()

X = iris.data
y = iris.target

print("Features:", X.shape)
print("Labels:", y.shape)
print("Classes:", iris.target_names)


# CELL 3: Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# CELL 4: Normalize input features

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# CELL 5: Convert labels into one-hot encoding

encoder = OneHotEncoder(sparse_output=False)

y_train = encoder.fit_transform(y_train.reshape(-1, 1))
y_test = encoder.transform(y_test.reshape(-1, 1))

print("Training data shape:", X_train.shape)
print("Encoded labels shape:", y_train.shape)


# CELL 6: Define function to create MLP model

def create_model(learning_rate):

    model = Sequential([

        # Input layer and first hidden layer
        Dense(16, activation='relu', input_shape=(4,)),

        # Second hidden layer
        Dense(8, activation='relu'),

        # Output layer for 3 classes
        Dense(3, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# CELL 7: Train model with different learning rates

learning_rates = [0.001, 0.01, 0.1]

results = {}

for lr in learning_rates:

    print("\nTraining with learning rate:", lr)

    model = create_model(lr)

    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=8,
        validation_split=0.2,
        verbose=0
    )

    results[lr] = history

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    print("Test Accuracy:", test_accuracy)


# CELL 8: Compare training accuracy for different learning rates

plt.figure(figsize=(10, 5))

for lr in learning_rates:

    plt.plot(
        results[lr].history['accuracy'],
        label=f'Learning Rate {lr}'
    )

plt.title("Effect of Learning Rate on Training Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.show()


# CELL 9: Compare training loss for different learning rates

plt.figure(figsize=(10, 5))

for lr in learning_rates:

    plt.plot(
        results[lr].history['loss'],
        label=f'Learning Rate {lr}'
    )

plt.title("Effect of Learning Rate on Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.show()


# CELL 10: Train final MLP model

final_model = create_model(0.001)

final_history = final_model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=8,
    validation_split=0.2,
    verbose=1
)


# CELL 11: Evaluate final model

test_loss, test_accuracy = final_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nFinal Model Results")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# CELL 12: Make predictions

y_pred = final_model.predict(X_test)

y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print("\nClassification Report:\n")

print(
    classification_report(
        y_true_classes,
        y_pred_classes,
        target_names=iris.target_names
    )
)


# CELL 13: Plot final model accuracy and loss

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)

plt.plot(
    final_history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    final_history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title("MLP Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()


plt.subplot(1, 2, 2)

plt.plot(
    final_history.history['loss'],
    label='Training Loss'
)

plt.plot(
    final_history.history['val_loss'],
    label='Validation Loss'
)

plt.title("MLP Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.show()
