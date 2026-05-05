# ==========================================
# ASSIGNMENT 5: DATA ANALYTICS II (FIXED)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix


# ------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------

df = pd.read_csv('Social_Network_Ads.csv')

print("First 5 rows:")
print(df.head())


# ------------------------------------------
# STEP 2.1: CLEAN COLUMN NAMES (IMPORTANT)
# ------------------------------------------

df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(' ', '')


# ------------------------------------------
# STEP 3: DATA PREPROCESSING
# ------------------------------------------

# Drop User ID
df.drop('UserID', axis=1, inplace=True)

# Clean Gender values
df['Gender'] = df['Gender'].str.strip()

# Encode Gender
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

# Check for errors
print("\nMissing after encoding:")
print(df.isnull().sum())


# ------------------------------------------
# STEP 4: FEATURE SELECTION
# ------------------------------------------

X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']


# ------------------------------------------
# STEP 5: TRAIN-TEST SPLIT
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


# ------------------------------------------
# STEP 6: FEATURE SCALING
# ------------------------------------------

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ------------------------------------------
# STEP 7: MODEL
# ------------------------------------------

model = LogisticRegression()
model.fit(X_train, y_train)


# ------------------------------------------
# STEP 8: PREDICTION
# ------------------------------------------

y_pred = model.predict(X_test)


# ------------------------------------------
# STEP 9: CONFUSION MATRIX
# ------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Safe extraction
if cm.shape == (2,2):
    TN, FP, FN, TP = cm.ravel()
else:
    print("Not binary classification")


# ------------------------------------------
# STEP 10: METRICS
# ------------------------------------------

accuracy = (TP + TN) / (TP + TN + FP + FN)
error_rate = 1 - accuracy
precision = TP / (TP + FP)
recall = TP / (TP + FN)

print("\nPerformance Metrics:")
print("Accuracy:", accuracy)
print("Error Rate:", error_rate)
print("Precision:", precision)
print("Recall:", recall)


# ------------------------------------------
# STEP 11: VISUALIZATION
# ------------------------------------------

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()