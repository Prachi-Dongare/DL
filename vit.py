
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

from torch.utils.data import DataLoader
from torchvision.models import vit_b_16, ViT_B_16_Weights

from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix
from sklearn.metrics import classification_report


# ============================================================
# CELL 2: CHECK GPU AVAILABILITY
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# ============================================================
# CELL 3: DEFINE CIFAR-10 CLASSES
# ============================================================

class_names = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

num_classes = 10

print("Classes:", class_names)


# ============================================================
# CELL 4: IMAGE PREPROCESSING
# ============================================================

weights = ViT_B_16_Weights.DEFAULT

transform = weights.transforms()


# ============================================================
# CELL 5: LOAD CIFAR-10 DATASET
# ============================================================

train_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))


# ============================================================
# CELL 6: CREATE DATALOADERS
# ============================================================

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


# ============================================================
# CELL 7: LOAD PRE-TRAINED VISION TRANSFORMER
# ============================================================

model = vit_b_16(weights=weights)

# Freeze pre-trained model parameters
for param in model.parameters():
    param.requires_grad = False

# Replace final classification layer
model.heads.head = nn.Linear(
    model.heads.head.in_features,
    num_classes
)

model = model.to(device)

print(model)


# ============================================================
# CELL 8: DEFINE LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.heads.parameters(),
    lr=0.001
)


# ============================================================
# CELL 9: TRAIN THE MODEL
# ============================================================

epochs = 5

for epoch in range(epochs):

    model.train()
    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {running_loss/len(train_loader):.4f}"
    )


# ============================================================
# CELL 10: EVALUATE THE MODEL
# ============================================================

model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())


# ============================================================
# CELL 11: CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred,
    average='weighted',
    zero_division=0
)

recall = recall_score(
    y_true, y_pred,
    average='weighted',
    zero_division=0
)

f1 = f1_score(
    y_true, y_pred,
    average='weighted',
    zero_division=0
)

print("\nViT Evaluation Results")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


# ============================================================
# CELL 12: DISPLAY CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))


# ============================================================
# CELL 13: DISPLAY CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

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

plt.title("Vision Transformer Confusion Matrix")

plt.show()
