# Step 1: Import Libraries
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt




from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 2: Load Dataset
df = pd.read_csv("student_performance.csv")

# Step 3: Explore Data
print(df.head())
print(df.info())

# Step 4: Data Cleaning
# Check missing values
print(df.isnull().sum())

# Remove missing values (if any)
df = df.dropna()

# Remove duplicates (optional but good practice)
df = df.drop_duplicates()

# Step 5: Select ONE feature (Simple Linear Regression)
X = df[['weekly_self_study_hours']]      # Independent variable
y = df['total_score']       # Dependent variable

# Step 6: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Create Model
model = LinearRegression()

# Step 8: Train Model
model.fit(X_train, y_train)

# Step 9: Predictions
y_pred = model.predict(X_test)

# Step 10: Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("R-squared:", r2)

# Step 11: Visualization
plt.scatter(X_test, y_test, color='blue', label='Actual Data')
plt.plot(X_test, y_pred, color='red', label='Regression Line')
plt.xlabel("Weekly Study Effort")
plt.ylabel("Total Score")
plt.title("Simple Linear Regression")
plt.legend()
plt.savefig("graph.png")




# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 2: Load Dataset
df = pd.read_csv("student_performance.csv")

# Step 3: Explore Data
print(df.head())
print(df.info())

# Step 4: Data Cleaning
# Check missing values
print(df.isnull().sum())

# Remove missing values (if any)
df = df.dropna()

# Remove duplicates (optional but good practice)
df = df.drop_duplicates()

# Step 5: Select ONE feature (Simple Linear Regression)
X = df[['weekly_se']]      # Independent variable
y = df['total_scor']       # Dependent variable

# Step 6: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Create Model
model = LinearRegression()

# Step 8: Train Model
model.fit(X_train, y_train)

# Step 9: Predictions
y_pred = model.predict(X_test)

# Step 10: Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("R-squared:", r2)

# Step 11: Visualization
plt.scatter(X_test, y_test, color='blue', label='Actual Data')
plt.plot(X_test, y_pred, color='red', label='Regression Line')
plt.xlabel("Weekly Study Effort")
plt.ylabel("Total Score")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()