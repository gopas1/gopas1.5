# ==========================================
# ASSIGNMENT 4: DATA ANALYTICS I (FIXED)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------

# Correct file name
df = pd.read_csv('HousingData.csv')

print("First 5 rows:")
print(df.head())


# ------------------------------------------
# STEP 2.1: HANDLE 'NA' VALUES
# ------------------------------------------

# Replace string 'NA' with actual NaN
df.replace('NA', np.nan, inplace=True)

# Convert all columns to numeric
df = df.astype(float)

# Fill missing values with column mean
df.fillna(df.mean(), inplace=True)


# ------------------------------------------
# STEP 3: DATA UNDERSTANDING
# ------------------------------------------

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())


# ------------------------------------------
# STEP 4: CHECK MISSING VALUES
# ------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())


# ------------------------------------------
# STEP 5: FEATURE SELECTION
# ------------------------------------------

X = df.drop('MEDV', axis=1)
y = df['MEDV']


# ------------------------------------------
# STEP 6: TRAIN-TEST SPLIT
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ------------------------------------------
# STEP 7: MODEL TRAINING
# ------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)


# ------------------------------------------
# STEP 8: PREDICTION
# ------------------------------------------

y_pred = model.predict(X_test)

print("\nPredicted values:")
print(y_pred[:5])


# ------------------------------------------
# STEP 9: EVALUATION
# ------------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# ------------------------------------------
# STEP 10: VISUALIZATION
# ------------------------------------------

plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.show()


# ------------------------------------------
# STEP 11: COEFFICIENTS
# ------------------------------------------

coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nFeature Coefficients:")
print(coefficients.sort_values(by='Coefficient', ascending=False))