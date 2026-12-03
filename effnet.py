# ============================================================
# CELL 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.models import Model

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
# CELL 3: DEFINE CLASSES
# ============================================================

class_names = [
    'Zero', 'One', 'Two', 'Three', 'Four',
    'Five', 'Six', 'Seven', 'Eight', 'Nine'
]

num_classes = 10

print("Classes:", class_names)


# ============================================================
# CELL 4: LOAD MNIST DATASET
# ============================================================

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Training Images:", x_train.shape)
print("Testing Images:", x_test.shape)


# ============================================================
# CELL 5: SELECT SMALL DATASET
# ============================================================

x_train = x_train[:5000]
y_train = y_train[:5000]

x_test = x_test[:1000]
y_test = y_test[:1000]

print("Selected Training Images:", len(x_train))
print("Selected Testing Images:", len(x_test))


# ============================================================
# CELL 6: PREPROCESS IMAGES
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 32

def preprocess_image(image, label):

    # Add channel dimension
    image = tf.expand_dims(image, axis=-1)

    # Convert grayscale to RGB
    image = tf.image.grayscale_to_rgb(image)

    # Resize image to 224 x 224
    image = tf.image.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    return image, label


# Create training dataset
train_ds = tf.data.Dataset.from_tensor_slices(
    (x_train, y_train)
)

train_ds = train_ds.shuffle(1000)

train_ds = train_ds.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

train_ds = train_ds.batch(BATCH_SIZE)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)


# Create testing dataset
test_ds = tf.data.Dataset.from_tensor_slices(
    (x_test, y_test)
)

test_ds = test_ds.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE)

test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

print("Image preprocessing completed!")


# ============================================================
# CELL 7: LOAD PRETRAINED EFFICIENTNETB0
# ============================================================

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3),
    pooling='avg'
)

# Freeze pretrained layers
base_model.trainable = False

print("EfficientNetB0 loaded successfully!")


# ============================================================
# CELL 8: BUILD CLASSIFICATION MODEL
# ============================================================

inputs = Input(shape=(224, 224, 3))

# Extract image features
x = base_model(inputs, training=False)

# Add dropout
x = Dropout(0.3)(x)

# Output layer for 10 digit classes
outputs = Dense(
    num_classes,
    activation='softmax'
)(x)

# Create final model
model = Model(inputs, outputs)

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
    train_ds,
    epochs=3,
    validation_data=test_ds
)


# ============================================================
# CELL 11: PLOT TRAINING ACCURACY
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

plt.title('EfficientNetB0 Training Accuracy')

plt.legend()
plt.show()


# ============================================================
# CELL 12: PREDICT USING TESTING DATA
# ============================================================

y_prob = model.predict(test_ds)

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

print("\nEfficientNetB0 Evaluation Results")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# ============================================================
# CELL 14: DISPLAY CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(10),
    target_names=class_names,
    zero_division=0
))


# ============================================================
# CELL 15: DISPLAY CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(10)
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

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.title("EfficientNetB0 Confusion Matrix")

plt.show()


# ============================================================
# CELL 16: DISPLAY SAMPLE PREDICTIONS
# ============================================================

plt.figure(figsize=(12, 5))

for i in range(5):

    plt.subplot(1, 5, i + 1)

    plt.imshow(x_test[i], cmap='gray')

    plt.title(
        f"Actual: {class_names[y_test[i]]}\n"
        f"Predicted: {class_names[y_pred[i]]}"
    )

    plt.axis('off')

plt.tight_layout()
plt.show()
