# ============================================================
# CELL 1: INSTALL AND IMPORT LIBRARIES
# ============================================================

!pip install -q librosa

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import os
import zipfile

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# CELL 2: CHECK GPU AVAILABILITY
# ============================================================

print("TensorFlow Version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))


# ============================================================
# CELL 3: DOWNLOAD AND EXTRACT DATASET
# ============================================================

url = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"

zip_path = tf.keras.utils.get_file(
    fname="mini_speech_commands.zip",
    origin=url,
    extract=False
)

dataset_dir = "/content/mini_speech_commands"

# Extract dataset if it does not already exist
if not os.path.isdir(dataset_dir):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("/content/")

print("Dataset downloaded and extracted successfully!")
print("Dataset path:", dataset_dir)


# ============================================================
# CELL 4: GET AUDIO CLASS NAMES
# ============================================================

class_names = sorted([
    folder for folder in os.listdir(dataset_dir)
    if os.path.isdir(os.path.join(dataset_dir, folder))
    and not folder.startswith("_")
])

num_classes = len(class_names)

print("Audio Classes:", class_names)
print("Number of Classes:", num_classes)

assert num_classes > 0, "No audio class folders found!"


# ============================================================
# CELL 5: LOAD AUDIO AND EXTRACT MFCC FEATURES
# ============================================================

X = []
y = []

sample_rate = 16000
max_length = 16000

for label, class_name in enumerate(class_names):

    folder_path = os.path.join(dataset_dir, class_name)

    for file_name in os.listdir(folder_path):

        if file_name.lower().endswith(".wav"):

            file_path = os.path.join(folder_path, file_name)

            # Load audio file
            audio, sr = librosa.load(
                file_path,
                sr=sample_rate
            )

            # Make all audio files equal in length
            if len(audio) < max_length:
                audio = np.pad(
                    audio,
                    (0, max_length - len(audio))
                )
            else:
                audio = audio[:max_length]

            # Extract MFCC features
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sample_rate,
                n_mfcc=40,
                n_fft=400,
                hop_length=160
            )

            X.append(mfcc)
            y.append(label)


# Convert into NumPy arrays
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

# Add channel dimension for CNN
X = X[..., np.newaxis]

print("Feature Shape:", X.shape)
print("Label Shape:", y.shape)


# ============================================================
# CELL 6: SPLIT DATASET INTO TRAINING AND TESTING
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ============================================================
# CELL 7: NORMALIZE MFCC FEATURES
# ============================================================

# Calculate mean and standard deviation using training data
mean = np.mean(X_train)
std = np.std(X_train)

# Normalize training and testing data
X_train = (X_train - mean) / (std + 1e-8)
X_test = (X_test - mean) / (std + 1e-8)

print("Normalization completed!")


# ============================================================
# CELL 8: BUILD CNN MODEL
# ============================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=X_train.shape[1:]
    ),

    # First convolution layer
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second convolution layer
    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    # Flatten feature maps
    tf.keras.layers.Flatten(),

    # Fully connected layer
    tf.keras.layers.Dense(
        128,
        activation='relu'
    ),

    # Output layer
    tf.keras.layers.Dense(
        num_classes,
        activation='softmax'
    )
])

model.summary()


# ============================================================
# CELL 9: COMPILE THE MODEL
# ============================================================

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# ============================================================
# CELL 10: TRAIN THE MODEL
# ============================================================

history = model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=32,
    validation_split=0.2,
    shuffle=True
)


# ============================================================
# CELL 11: PLOT TRAINING AND VALIDATION ACCURACY
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Audio Classification Accuracy')

plt.legend()
plt.grid()
plt.show()


# ============================================================
# CELL 12: PREDICT USING TESTING DATA
# ============================================================

y_prob = model.predict(X_test)

y_pred = np.argmax(y_prob, axis=1)


# ============================================================
# CELL 13: CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average='weighted',
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average='weighted',
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average='weighted',
    zero_division=0
)

print("\nAudio Classification Results")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(num_classes),
        target_names=class_names,
        zero_division=0
    )
)


# ============================================================
# CELL 14: DISPLAY CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(num_classes)
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Audio Classification Confusion Matrix")

plt.show()


# ============================================================
# CELL 15: DISPLAY SAMPLE PREDICTIONS
# ============================================================

for i in range(min(5, len(y_test))):

    predicted_class = class_names[y_pred[i]]
    actual_class = class_names[y_test[i]]

    print("Actual:", actual_class)
    print("Predicted:", predicted_class)
    print("-----------------------")
