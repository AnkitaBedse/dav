import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
df = pd.read_csv("data.csv")

# Input (text) and Output (label)
X = df["text"]
y = df["label"]

# Convert text → numbers
cv = CountVectorizer()
X = cv.fit_transform(X)

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Test with new message
sample = ["Congratulations! You won a free prize"]
sample_vector = cv.transform(sample)
print("Prediction:", model.predict(sample_vector))