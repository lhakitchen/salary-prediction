# ---- New Cell ----
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv(r"C:\Users\Karishma kant\Downloads\Salary_dataset.csv")

# 2. Clean column names (removes spaces or hidden characters)
df.columns = df.columns.str.strip()

# 3. Check the first few rows
print(df.head())

print(df.tail())

print(df.info())

# 4. Check for nulls
print("Missing values:\n", df.isnull().sum())

# 5. Drop rows with missing values (if any)
df.dropna(inplace=True)

# 6. Define input (X) and output (y)
X = df[['YearsExperience']]  # must be 2D
y = df['Salary']             # 1D

# 7. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 8. Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 9. Predict
y_pred = model.predict(X_test)

# 10. Evaluation
import numpy as np
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")


# 11. Visualize Predictions
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Salary Prediction")
plt.legend()
plt.show()




# 12. Save Predictions to CSV
output_df = pd.DataFrame({'YearsExperience': X_test.values.flatten(), 'ActualSalary': y_test.values, 'PredictedSalary': y_pred})
output_df.to_csv('salary_predictions.csv', index=False)

print("Predictions saved to salary_predictions.csv")
print (output_df)



git init
git add README.md
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/lhakitchen/salary-prediction.git
git push -u origin main