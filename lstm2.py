# CELL 1: Import required libraries

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# CELL 2: Load IMDB dataset

vocab_size = 10000
max_length = 200

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=vocab_size
)

print("Training samples:", len(x_train))
print("Testing samples:", len(x_test))


# CELL 3: Pad sequences

x_train = pad_sequences(
    x_train,
    maxlen=max_length,
    padding='post',
    truncating='post'
)

x_test = pad_sequences(
    x_test,
    maxlen=max_length,
    padding='post',
    truncating='post'
)

print("Training shape:", x_train.shape)
print("Testing shape:", x_test.shape)


# CELL 4: Build LSTM model

model = Sequential([

    # Convert word indexes into dense vectors
    Embedding(
        input_dim=vocab_size,
        output_dim=64
    ),

    # LSTM layer for learning sequence information
    LSTM(64),

    # Dropout to reduce overfitting
    Dropout(0.5),

    # Output layer for binary classification
    Dense(1, activation='sigmoid')
])

model.summary()


# CELL 5: Compile the model

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# CELL 6: Train the model

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)


# CELL 7: Plot training accuracy and loss

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title('LSTM Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()


plt.subplot(1, 2, 2)

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title('LSTM Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.show()


# CELL 8: Evaluate the model

loss, test_accuracy = model.evaluate(x_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", test_accuracy)


# CELL 9: Make predictions

y_prob = model.predict(x_test)

y_pred = (y_prob >= 0.5).astype(int).flatten()


# CELL 10: Calculate evaluation metrics

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

print("\nLSTM Evaluation Results")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-score :", f1)


# CELL 11: Display classification report

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=['Negative', 'Positive'],
        zero_division=0
    )
)


# CELL 12: Display confusion matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Negative', 'Positive'],
    yticklabels=['Negative', 'Positive']
)

plt.xlabel('Predicted Labels')
plt.ylabel('Actual Labels')
plt.title('LSTM Confusion Matrix')

plt.show()


# CELL 13: Test with sample reviews

sample_reviews = [
    "This movie was fantastic and I really enjoyed it",
    "The movie was boring and a complete waste of time"
]

word_index = imdb.get_word_index()

def encode_review(review):

    words = review.lower().split()

    sequence = [
        word_index.get(word, 2) + 3
        for word in words
    ]

    return sequence


sample_sequences = [
    encode_review(review) for review in sample_reviews
]

sample_padded = pad_sequences(
    sample_sequences,
    maxlen=max_length,
    padding='post',
    truncating='post'
)

predictions = model.predict(sample_padded)

for i, prediction in enumerate(predictions):

    sentiment = (
        "Positive" if prediction[0] >= 0.5 else "Negative"
    )

    print("\nReview:", sample_reviews[i])
    print("Predicted Sentiment:", sentiment)
