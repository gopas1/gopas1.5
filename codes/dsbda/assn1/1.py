# ==========================================
# ASSIGNMENT 1: DATA WRANGLING I (FIXED)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------

# Use correct file name
df = pd.read_csv('Titanic-Dataset.csv')

print("First 5 rows of dataset:")
print(df.head())


# ------------------------------------------
# STEP 2.1: STANDARDIZE COLUMN NAMES (VERY IMPORTANT)
# ------------------------------------------

# Makes code robust across datasets
df.columns = df.columns.str.strip()
df.columns = df.columns.str.lower()

# Now use lowercase everywhere


# ------------------------------------------
# STEP 3: BASIC DATA UNDERSTANDING
# ------------------------------------------

print("\nShape of dataset:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nDataset info:")
print(df.info())


# ------------------------------------------
# STEP 4: DATA PREPROCESSING
# ------------------------------------------

print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())


# ------------------------------------------
# STEP 5: DATA FORMATTING
# ------------------------------------------

print("\nData types before conversion:")
print(df.dtypes)

# Convert to categorical
df['survived'] = df['survived'].astype('category')
df['pclass'] = df['pclass'].astype('category')

print("\nData types after conversion:")
print(df.dtypes)


# ------------------------------------------
# STEP 6: HANDLE MISSING VALUES
# ------------------------------------------

# Fill Age
df['age'].fillna(df['age'].mean(), inplace=True)

# Fill Embarked
df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

# Drop Cabin safely
if 'cabin' in df.columns:
    df.drop('cabin', axis=1, inplace=True)

print("\nMissing values after handling:")
print(df.isnull().sum())


# ------------------------------------------
# STEP 7: DATA NORMALIZATION
# ------------------------------------------

df['age_norm'] = (df['age'] - df['age'].min()) / (df['age'].max() - df['age'].min())
df['fare_norm'] = (df['fare'] - df['fare'].min()) / (df['fare'].max() - df['fare'].min())

print("\nNormalized columns preview:")
print(df[['age', 'age_norm', 'fare', 'fare_norm']].head())


# ------------------------------------------
# STEP 8: CONVERT CATEGORICAL TO NUMERICAL
# ------------------------------------------

# Encode Sex
df['sex'] = df['sex'].map({'male': 0, 'female': 1})

# One-hot encoding
df = pd.get_dummies(df, columns=['embarked'])

print("\nDataset after encoding:")
print(df.head())


# ------------------------------------------
# STEP 9: VISUALIZATION
# ------------------------------------------

plt.figure(figsize=(8,5))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.show()


# ------------------------------------------
# STEP 10: FINAL OUTPUT
# ------------------------------------------

print("\nFinal dataset info:")
print(df.info())

print("\nFinal dataset shape:")
print(df.shape)

print("\nFinal dataset preview:")
print(df.head())