# ==========================================
# ASSIGNMENT 8: DATA VISUALIZATION I (FINAL)
# Titanic Dataset using Seaborn
# ==========================================

# ------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ------------------------------------------
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# ------------------------------------------
# STEP 2: LOAD BUILT-IN TITANIC DATASET
# ------------------------------------------

# Load dataset directly from seaborn
df = sns.load_dataset('titanic')

print("First 5 rows:")
print(df.head())


# ------------------------------------------
# STEP 3: BASIC INFO
# ------------------------------------------

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# ------------------------------------------
# STEP 4: FIND PATTERNS IN DATA
# ------------------------------------------

# 1. Survival count
plt.figure()
sns.countplot(x='survived', data=df)
plt.title("Survival Count (0 = No, 1 = Yes)")
plt.xlabel("Survived")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# 2. Survival by Gender
plt.figure()
sns.countplot(x='sex', hue='survived', data=df)
plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# 3. Survival by Passenger Class
plt.figure()
sns.countplot(x='pclass', hue='survived', data=df)
plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# 4. Age Distribution (handle missing values)
plt.figure()
sns.histplot(df['age'].dropna(), kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# 5. Fare vs Survival
plt.figure()
sns.boxplot(x='survived', y='fare', data=df)
plt.title("Fare vs Survival")
plt.xlabel("Survived")
plt.ylabel("Fare")
plt.tight_layout()
plt.show()


# ------------------------------------------
# STEP 5: HISTOGRAM OF FARE (MAIN QUESTION)
# ------------------------------------------

plt.figure()
sns.histplot(df['fare'], bins=30, kde=True)
plt.title("Distribution of Ticket Fare")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()