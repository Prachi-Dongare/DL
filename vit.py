# ============================================================
# CELL 1: IMPORT LIBRARIES
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision.models import vit_b_16, ViT_B_16_Weights
from torch.utils.data import DataLoader, Subset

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

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# CELL 3: LOAD PRETRAINED ViT WEIGHTS
# ============================================================

weights = ViT_B_16_Weights.DEFAULT

# Use the preprocessing required by pretrained ViT
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    weights.transforms()
])


# ============================================================
# CELL 4: LOAD FASHION-MNIST DATASET
# ============================================================

train_dataset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

class_names = train_dataset.classes

print("Classes:", class_names)


# ============================================================
# CELL 5: SELECT A SMALL DATASET SUBSET
# ============================================================

train_dataset = Subset(
    train_dataset,
    range(1000)
)

test_dataset = Subset(
    test_dataset,
    range(300)
)

print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))


# ============================================================
# CELL 6: CREATE DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=2,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=2,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# CELL 7: LOAD PRETRAINED VISION TRANSFORMER
# ============================================================

model = vit_b_16(weights=weights)

# Freeze pretrained model parameters
for param in model.parameters():
    param.requires_grad = False

# Replace final classification layer
model.heads.head = nn.Linear(
    model.heads.head.in_features,
    10
)

# Move model to GPU or CPU
model = model.to(device)

print(model)


# ============================================================
# CELL 8: DEFINE LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.heads.head.parameters(),
    lr=0.001
)


# ============================================================
# CELL 9: TRAIN THE MODEL
# ============================================================

epochs = 2

for epoch in range(epochs):

    model.train()

    # Keep frozen feature extractor in evaluation mode
    model.conv_proj.eval()
    model.encoder.eval()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update classifier weights
        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {running_loss / len(train_loader):.4f}"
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

        _, predicted = torch.max(outputs, 1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())


# ============================================================
# CELL 11: CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    average='weighted',
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average='weighted',
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average='weighted',
    zero_division=0
)

print("\nViT Evaluation Results")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-score :", f1)


# ============================================================
# CELL 12: CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=np.arange(10),
        target_names=class_names,
        zero_division=0
    )
)


# ============================================================
# CELL 13: DISPLAY CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(10)
)

plt.figure(figsize=(10, 8))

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
plt.title("Vision Transformer Confusion Matrix")

plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()


# ============================================================
# CELL 14: DISPLAY SAMPLE PREDICTIONS
# ============================================================

model.eval()

images, labels = next(iter(test_loader))

with torch.no_grad():

    outputs = model(images.to(device))

    _, predictions = torch.max(outputs, 1)

plt.figure(figsize=(12, 6))

for i in range(5):

    # Original Fashion-MNIST image
    img = images[i][0].numpy()

    plt.subplot(1, 5, i + 1)

    plt.imshow(img, cmap='gray')

    plt.title(
        f"Actual: {class_names[labels[i]]}\n"
        f"Predicted: {class_names[predictions[i].item()]}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()
