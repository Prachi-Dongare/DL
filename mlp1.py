# CELL 1: Import required libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import seaborn as sns

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input


# CELL 2: Load Iris dataset

iris = load_iris()

X = iris.data
y = iris.target

class_names = iris.target_names

print("Dataset Features Shape:", X.shape)
print("Dataset Labels Shape:", y.shape)
print("Classes:", class_names)


# CELL 3: Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# CELL 4: Normalize the input features

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Data normalization completed!")


# CELL 5: Build MLP model

model = Sequential([

    # Input layer
    Input(shape=(4,)),

    # First hidden layer
    Dense(16, activation='relu'),

    # Second hidden layer
    Dense(8, activation='relu'),

    # Output layer for 3 classes
    Dense(3, activation='softmax')
])

model.summary()


# CELL 6: Compile the model

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# CELL 7: Train the model

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=8,
    validation_split=0.2,
    verbose=1
)


# CELL 8: Evaluate the model

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nModel Evaluation")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# CELL 9: Make predictions

y_prob = model.predict(X_test)

y_pred = np.argmax(y_prob, axis=1)


# CELL 10: Calculate evaluation metrics

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names
    )
)


# CELL 11: Display confusion matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Labels")
plt.ylabel("Actual Labels")
plt.title("MLP Confusion Matrix")

plt.show()


# CELL 12: Plot training and validation accuracy

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()


# CELL 13: Plot training and validation loss

plt.subplot(1, 2, 2)

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()


# CELL 14: Predict a sample flower

sample = X_test[0].reshape(1, -1)

prediction = model.predict(sample)

predicted_class = np.argmax(prediction)

print("\nSample Prediction")
print("Predicted Flower:", class_names[predicted_class])
print("Actual Flower:", class_names[y_test[0]])
