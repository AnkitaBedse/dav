# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 2: Load Dataset
df = pd.read_csv("Iris.csv")

# Step 3: Explore Data
print(df.head())
print(df.info())

# Step 4: Data Cleaning
print(df.isnull().sum())
df = df.dropna()

# Drop unnecessary column
df = df.drop(columns=['Id'])

# Step 5: Encode Categorical Variable (Species)
df['Species'] = df['Species'].astype('category').cat.codes

# Step 6: Define Features and Target
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
y = df['Species']

# Step 7: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Create Model
model = LogisticRegression(max_iter=200)

# Step 9: Train Model
model.fit(X_train, y_train)

# Step 10: Predictions
y_pred = model.predict(X_test)

# Step 11: Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))