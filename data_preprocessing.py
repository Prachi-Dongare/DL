# CELL 1: Import required libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# CELL 2: Load the Wine dataset

wine = load_wine()

X = wine.data
y = wine.target

# Convert dataset into DataFrame
df = pd.DataFrame(
    X,
    columns=wine.feature_names
)

df['target'] = y

print("First five rows:")
print(df.head())

print("\nDataset Shape:", df.shape)


# CELL 3: Explore the dataset

print("\nDataset Information:")
print(df.info())

print("\nStatistical Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Distribution:")
print(df['target'].value_counts())


# CELL 4: Handle missing values

# Check for missing values
print("Missing values before preprocessing:")
print(df.isnull().sum().sum())

# Fill missing numerical values with column mean
df.fillna(df.mean(), inplace=True)

print("Missing values after preprocessing:")
print(df.isnull().sum().sum())


# CELL 5: Separate features and target

X = df.drop('target', axis=1)
y = df['target']

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)


# CELL 6: Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# CELL 7: Normalize the data

scaler = StandardScaler()

# Fit scaler only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Apply same scaling to test data
X_test_scaled = scaler.transform(X_test)

print("\nNormalized Training Data:")
print(X_train_scaled[:5])

print("\nNormalized Testing Data:")
print(X_test_scaled[:5])


# CELL 8: Visualize class distribution

plt.figure(figsize=(7, 5))

sns.countplot(x=y)

plt.title("Wine Dataset Class Distribution")
plt.xlabel("Wine Class")
plt.ylabel("Number of Samples")

plt.show()


# CELL 9: Visualize feature distribution

df.hist(
    figsize=(15, 12),
    bins=20,
    color='skyblue',
    edgecolor='black'
)

plt.suptitle("Wine Dataset Feature Distribution")

plt.tight_layout()
plt.show()


# CELL 10: Display correlation heatmap

plt.figure(figsize=(12, 9))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Feature Correlation Heatmap")

plt.show()


# CELL 11: Compare data before and after normalization

feature_name = X.columns[0]

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)

plt.hist(X_train[feature_name], bins=20, edgecolor='black')

plt.title("Before Normalization")
plt.xlabel(feature_name)
plt.ylabel("Frequency")


plt.subplot(1, 2, 2)

plt.hist(X_train_scaled[:, 0], bins=20, edgecolor='black')

plt.title("After Normalization")
plt.xlabel("Normalized Values")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# CELL 12: Final output

print("\nData Preprocessing Completed Successfully!")

print("Original Dataset Shape:", df.shape)
print("Training Samples:", X_train_scaled.shape[0])
print("Testing Samples:", X_test_scaled.shape[0])
print("Number of Features:", X_train_scaled.shape[1])
print("Number of Classes:", len(np.unique(y)))
