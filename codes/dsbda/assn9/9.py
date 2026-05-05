# ==========================================
# ASSIGNMENT 9: DATA VISUALIZATION II (FINAL)
# Boxplot: Age vs Gender vs Survival
# ==========================================

# ------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ------------------------------------------
import seaborn as sns
import matplotlib.pyplot as plt


# ------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------

df = sns.load_dataset('titanic')

print("First 5 rows:")
print(df.head())


# ------------------------------------------
# STEP 3: HANDLE MISSING VALUES (IMPORTANT)
# ------------------------------------------

# Drop missing age values for clean boxplot
df_clean = df.dropna(subset=['age'])


# ------------------------------------------
# STEP 4: BOXPLOT (MAIN QUESTION)
# ------------------------------------------

plt.figure(figsize=(8,6))

sns.boxplot(x='sex', y='age', hue='survived', data=df_clean)

plt.title("Age Distribution by Gender and Survival")
plt.xlabel("Gender")
plt.ylabel("Age")

plt.tight_layout()
plt.show()