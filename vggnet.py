# ============================================================
# CELL 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Input, Dense, Flatten, Dropout
from tensorflow.keras.models import Model

from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix
from sklearn.metrics import classification_report


# ============================================================
# CELL 2: CHECK GPU AVAILABILITY
# ============================================================

print("TensorFlow Version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))


# ============================================================
# CELL 3: DEFINE FASHION-MNIST CLASSES
# ============================================================

class_names = [
    'T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot'
]

num_classes = 10

print("Classes:", class_names)


# ============================================================
# CELL 4: LOAD FASHION-MNIST DATASET
# ============================================================

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Select smaller subset
x_train = x_train[:3000]
y_train = y_train[:3000]

x_test = x_test[:600]
y_test = y_test[:600]

print("Training Images:", x_train.shape)
print("Testing Images:", x_test.shape)


# ============================================================
# CELL 5: PREPROCESS AND RESIZE IMAGES
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 32

def preprocess_image(image, label):

    # Add channel dimension
    image = tf.expand_dims(image, axis=-1)

    # Convert grayscale to RGB
    image = tf.image.grayscale_to_rgb(image)

    # Resize images
    image = tf.image.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    # Apply VGG16 preprocessing
    image = tf.keras.applications.vgg16.preprocess_input(image)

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


# ============================================================
# CELL 6: LOAD PRE-TRAINED VGG16 MODEL
# ============================================================

base_model = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pre-trained layers
base_model.trainable = False


# ============================================================
# CELL 7: ADD CLASSIFICATION LAYERS
# ============================================================

inputs = Input(shape=(224, 224, 3))

# Extract image features
x = base_model(inputs, training=False)

# Flatten feature maps
x = Flatten()(x)

# Add dense layer
x = Dense(256, activation='relu')(x)

# Add dropout
x = Dropout(0.5)(x)

# Output layer
outputs = Dense(
    num_classes,
    activation='softmax'
)(x)

# Create final model
model = Model(inputs, outputs)

model.summary()


# ============================================================
# CELL 8: COMPILE THE MODEL
# ============================================================

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# ============================================================
# CELL 9: TRAIN THE MODEL
# ============================================================

history = model.fit(
    train_ds,
    epochs=3
)


# ============================================================
# CELL 10: PLOT TRAINING ACCURACY
# ============================================================

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.xlabel('Epochs')
plt.ylabel('Accuracy')

plt.title('VGG16 Training Accuracy')

plt.legend()
plt.show()


# ============================================================
# CELL 11: PREDICT USING TESTING DATA
# ============================================================

y_prob = model.predict(test_ds)

y_pred = np.argmax(y_prob, axis=1)


# ============================================================
# CELL 12: CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average='weighted',
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average='weighted',
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average='weighted',
    zero_division=0
)

print("\nVGG16 Evaluation Results")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# ============================================================
# CELL 13: DISPLAY CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0
))


# ============================================================
# CELL 14: DISPLAY CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))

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

plt.title("VGG16 Confusion Matrix")

plt.show()
