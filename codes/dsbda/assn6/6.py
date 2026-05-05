# ==========================================
# ASSIGNMENT 6: DATA ANALYTICS III (FIXED)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


# ------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------

df = pd.read_csv('Iris.csv')   # correct file name

print("First 5 rows:")
print(df.head())


# ------------------------------------------
# STEP 2.1: CLEAN COLUMN NAMES
# ------------------------------------------

df.columns = df.columns.str.strip()
df.columns = df.columns.str.lower()
df.columns = df.columns.str.replace('cm', '')
df.columns = df.columns.str.replace(' ', '')

# Now columns:
# id, sepallength, sepalwidth, petallength, petalwidth, species


# ------------------------------------------
# STEP 3: DATA PREPROCESSING
# ------------------------------------------

print("\nDataset Info:")
print(df.info())

# Drop ID column (important)
df.drop('id', axis=1, inplace=True)

# Features
X = df.drop('species', axis=1)

# Target
y = df['species']


# ------------------------------------------
# STEP 4: TRAIN-TEST SPLIT
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


# ------------------------------------------
# STEP 5: NAÏVE BAYES MODEL
# ------------------------------------------

model = GaussianNB()
model.fit(X_train, y_train)


# ------------------------------------------
# STEP 6: PREDICTION
# ------------------------------------------

y_pred = model.predict(X_test)

print("\nPredicted values:")
print(y_pred[:10])


# ------------------------------------------
# STEP 7: CONFUSION MATRIX
# ------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# ------------------------------------------
# STEP 8: PERFORMANCE METRICS
# ------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ------------------------------------------
# STEP 9: VISUALIZATION
# ------------------------------------------

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Naïve Bayes")
plt.show()