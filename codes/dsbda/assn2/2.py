# ==========================================
# ASSIGNMENT 2: DATA WRANGLING II
# Academic Performance Dataset
# ==========================================

# ------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ------------------------------------------
# STEP 2: LOAD DATASET FROM TEXT FILE
# ------------------------------------------

# Load dataset
df = pd.read_csv('students.txt')

print("Initial Dataset:")
print(df)


# ------------------------------------------
# STEP 3: CHECK MISSING VALUES & INCONSISTENCIES
# ------------------------------------------

# Convert Attendance to numeric (invalid values become NaN)
df['Attendance'] = pd.to_numeric(df['Attendance'], errors='coerce')

print("\nMissing values before handling:")
print(df.isnull().sum())


# ------------------------------------------
# STEP 4: HANDLE MISSING VALUES
# ------------------------------------------

# Fill missing numerical values with mean
df['Maths'].fillna(df['Maths'].mean(), inplace=True)
df['Science'].fillna(df['Science'].mean(), inplace=True)
df['English'].fillna(df['English'].mean(), inplace=True)
df['Attendance'].fillna(df['Attendance'].mean(), inplace=True)

print("\nMissing values after handling:")
print(df.isnull().sum())


# ------------------------------------------
# STEP 5: DETECT OUTLIERS
# ------------------------------------------

# Using Boxplot to visualize outliers
plt.figure(figsize=(10,5))
sns.boxplot(data=df[['Maths','Science','English']])
plt.title("Boxplot for Outlier Detection")
plt.show()


# ------------------------------------------
# STEP 6: REMOVE OUTLIERS (IQR METHOD)
# ------------------------------------------

# Function to remove outliers using IQR
def remove_outliers(column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    df[column] = np.where(df[column] > upper, upper,
                         np.where(df[column] < lower, lower, df[column]))

# Apply for all numeric columns
for col in ['Maths','Science','English']:
    remove_outliers(col)

print("\nData after outlier treatment:")
print(df)


# ------------------------------------------
# STEP 7: DATA TRANSFORMATION
# ------------------------------------------

# Goal: Reduce skewness using Log Transformation

# Add +1 to avoid log(0)
df['Maths_log'] = np.log(df['Maths'] + 1)

# Compare distributions before and after
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
sns.histplot(df['Maths'], kde=True)
plt.title("Original Maths Distribution")

plt.subplot(1,2,2)
sns.histplot(df['Maths_log'], kde=True)
plt.title("Log Transformed Maths")

plt.show()


# ------------------------------------------
# STEP 8: FINAL DATASET
# ------------------------------------------

print("\nFinal Dataset:")
print(df)

print("\nFinal Dataset Info:")
print(df.info())