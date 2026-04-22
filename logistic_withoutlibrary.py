# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Step 2: Load Dataset
df = pd.read_csv("Iris.csv")

# Step 3: Data Cleaning
df = df.dropna()
df = df.drop(columns=['Id'])

# Convert to binary classification (Setosa vs Not Setosa)
df['Species'] = df['Species'].apply(lambda x: 1 if x == 'Iris-setosa' else 0)

# Step 4: Features & Target
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].values
y = df['Species'].values

# Step 5: Normalize Features (important for gradient descent)
X = (X - X.mean(axis=0)) / X.std(axis=0)

# Add bias column (1s)
X = np.c_[np.ones(X.shape[0]), X]

# Step 6: Initialize Parameters
theta = np.zeros(X.shape[1])
learning_rate = 0.01
iterations = 1000

# Step 7: Sigmoid Function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Step 8: Gradient Descent
for i in range(iterations):
    z = np.dot(X, theta)
    predictions = sigmoid(z)
    
    # Gradient
    gradient = np.dot(X.T, (predictions - y)) / len(y)
    
    # Update weights
    theta -= learning_rate * gradient

# Step 9: Predictions
z = np.dot(X, theta)
pred_probs = sigmoid(z)
y_pred = [1 if p >= 0.5 else 0 for p in pred_probs]

# Step 10: Accuracy
accuracy = np.mean(y_pred == y)
print("Accuracy:", accuracy)


plt.scatter(range(len(y)), y, label="Actual")
plt.scatter(range(len(y_pred)), y_pred, label="Predicted")

plt.xlabel("Data Points")
plt.ylabel("Class (0 or 1)")
plt.title("Model Output: Actual vs Predicted")

plt.legend()
plt.savefig("logistic_graph.png")