# ==========================================
# ASSIGNMENT 3: DESCRIPTIVE STATISTICS (FIXED)
# ==========================================

import pandas as pd
import numpy as np


# ------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------

df = pd.read_csv('Iris.csv')   # correct file name

print("First 5 rows of dataset:")
print(df.head())


# ------------------------------------------
# STEP 2.1: STANDARDIZE COLUMN NAMES
# ------------------------------------------

df.columns = df.columns.str.strip()
df.columns = df.columns.str.lower()
df.columns = df.columns.str.replace('cm', '')
df.columns = df.columns.str.replace(' ', '')

# Now columns become:
# id, sepallength, sepalwidth, petallength, petalwidth, species


# ------------------------------------------
# STEP 3: BASIC INFO
# ------------------------------------------

print("\nDataset Info:")
print(df.info())

print("\nDataset Description:")
print(df.describe())


# ------------------------------------------
# PART 1: GROUPED STATISTICS
# ------------------------------------------

grouped = df.groupby('species')

summary_stats = grouped.agg(['mean', 'median', 'min', 'max', 'std'])

print("\nSummary Statistics Grouped by Species:")
print(summary_stats)


# ------------------------------------------
# CREATE LIST OF NUMERIC VALUES
# ------------------------------------------

setosa_list = df[df['species'] == 'Iris-setosa']['sepallength'].tolist()
versicolor_list = df[df['species'] == 'Iris-versicolor']['sepallength'].tolist()
virginica_list = df[df['species'] == 'Iris-virginica']['sepallength'].tolist()

print("\nSepal Length values for each species:")
print("Setosa:", setosa_list[:5], "...")
print("Versicolor:", versicolor_list[:5], "...")
print("Virginica:", virginica_list[:5], "...")


# ------------------------------------------
# PART 2: SPECIES-WISE STATS
# ------------------------------------------

def species_stats(species_name):
    
    species_data = df[df['species'] == species_name]
    
    print(f"\nStatistics for {species_name}:")
    
    print("\nMean:")
    print(species_data.mean(numeric_only=True))
    
    print("\nStandard Deviation:")
    print(species_data.std(numeric_only=True))
    
    print("\nPercentiles:")
    print(species_data.quantile([0.25, 0.5, 0.75]))


species_stats('Iris-setosa')
species_stats('Iris-versicolor')
species_stats('Iris-virginica')


# ------------------------------------------
# ADDITIONAL
# ------------------------------------------

print("\nCount of each species:")
print(df['species'].value_counts())