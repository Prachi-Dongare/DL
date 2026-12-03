# ============================================================
# CELL 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision.models import alexnet, AlexNet_Weights
from torch.utils.data import DataLoader, Subset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Check GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ============================================================
# CELL 2: DEFINE IMAGE TRANSFORMATIONS
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# CELL 3: LOAD FASHION-MNIST DATASET
# ============================================================

full_train_dataset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

full_test_dataset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Select smaller subsets
train_dataset = Subset(full_train_dataset, range(3000))
test_dataset = Subset(full_test_dataset, range(600))

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

class_names = full_train_dataset.classes

print("Classes:", class_names)
print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))


# ============================================================
# CELL 4: LOAD PRE-TRAINED ALEXNET MODEL
# ============================================================

weights = AlexNet_Weights.DEFAULT
model = alexnet(weights=weights)

# Freeze feature extraction layers
for param in model.features.parameters():
    param.requires_grad = False

# Replace the final classification layer
model.classifier[6] = nn.Linear(4096, 10)

# Move model to GPU or CPU
model = model.to(device)

print(model)


# ============================================================
# CELL 5: DEFINE LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)


# ============================================================
# CELL 6: TRAIN THE MODEL
# ============================================================

epochs = 3

for epoch in range(epochs):

    model.train()
    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)

        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {running_loss / len(train_loader):.4f}"
    )


# ============================================================
# CELL 7: EVALUATE THE MODEL
# ============================================================

model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())


# ============================================================
# CELL 8: CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, average="weighted", zero_division=0
)

recall = recall_score(
    y_true, y_pred, average="weighted", zero_division=0
)

f1 = f1_score(
    y_true, y_pred, average="weighted", zero_division=0
)

print("\nEvaluation Results")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-score :", f1)


# ============================================================
# CELL 9: DISPLAY CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )
)


# ============================================================
# CELL 10: DISPLAY CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Labels")
plt.ylabel("Actual Labels")
plt.title("AlexNet Confusion Matrix")

plt.show()


# ============================================================
# CELL 11: DISPLAY SAMPLE PREDICTIONS
# ============================================================

images, labels = next(iter(test_loader))

images = images.to(device)

model.eval()

with torch.no_grad():
    outputs = model(images)
    _, predictions = torch.max(outputs, 1)

plt.figure(figsize=(12, 6))

for i in range(5):

    # Convert image back to display format
    img = images[i].cpu().permute(1, 2, 0).numpy()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    img = img * std + mean
    img = np.clip(img, 0, 1)

    plt.subplot(1, 5, i + 1)
    plt.imshow(img)

    plt.title(
        f"Actual: {class_names[labels[i]]}\n"
        f"Predicted: {class_names[predictions[i].item()]}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()
