# ==========================================
# ASSIGNMENT 10: DATA VISUALIZATION III (FIXED)
# Iris Dataset Analysis
# ==========================================

# ------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ------------------------------------------
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# ------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------

df = pd.read_csv('Iris.csv')   # correct file name

print("First 5 rows:")
print(df.head())


# ------------------------------------------
# STEP 2.1: CLEAN COLUMN NAMES (IMPORTANT)
# ------------------------------------------

df.columns = df.columns.str.strip()
df.columns = df.columns.str.lower()
df.columns = df.columns.str.replace('cm', '')
df.columns = df.columns.str.replace(' ', '')

# Columns become:
# id, sepallength, sepalwidth, petallength, petalwidth, species


# ------------------------------------------
# STEP 3: FEATURE TYPES
# ------------------------------------------

print("\nDataset Info:")
print(df.info())

print("\nFeature Data Types:")
print(df.dtypes)


# ------------------------------------------
# STEP 4: HISTOGRAMS
# ------------------------------------------

features = ['sepallength', 'sepalwidth', 'petallength', 'petalwidth']

for feature in features:
    plt.figure()
    sns.histplot(df[feature], kde=True)
    plt.title(f"Histogram of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()


# ------------------------------------------
# STEP 5: BOXPLOTS
# ------------------------------------------

for feature in features:
    plt.figure()
    sns.boxplot(y=df[feature])
    plt.title(f"Boxplot of {feature}")
    plt.ylabel(feature)
    plt.tight_layout()
    plt.show()


# ------------------------------------------
# STEP 6: BOXPLOT BY SPECIES
# ------------------------------------------

for feature in features:
    plt.figure()
    sns.boxplot(x='species', y=feature, data=df)
    plt.title(f"{feature} Distribution by Species")
    plt.tight_layout()
    plt.show()