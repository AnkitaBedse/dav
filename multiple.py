# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')  # for safe plotting

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 2: Load Dataset
df = pd.read_csv("student_performance.csv")

# Step 3: Explore Data
print(df.head())
print(df.info())

# Step 4: Data Cleaning
print(df.isnull().sum())
df = df.dropna()
df = df.drop_duplicates()

# Step 5: Feature Selection (MULTIPLE VARIABLES)
X = df[['weekly_self_study_hours', 'attendance_percentage', 'class_participation']]
y = df['total_score']

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 8: Predictions
y_pred = model.predict(X_test)

# Step 9: Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 10: Visualization
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")
plt.savefig("mlr_graph.png")


# plt.plot(y_test.values[:100], label='Actual')
# plt.plot(y_pred[:100], label='Predicted')

# plt.xlabel("Data Points")
# plt.ylabel("Score")
# plt.title("Actual vs Predicted (Line Plot)")
# plt.legend()

# plt.savefig("line_plot.png")

# plt.hist(y_test - y_pred, bins=30)

# plt.xlabel("Error")
# plt.ylabel("Frequency")
# plt.title("Error Distribution")

# plt.savefig("histogram.png")

