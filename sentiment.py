import pandas as pd
from textblob import TextBlob

# Load dataset
df = pd.read_csv("data2.csv")

# Apply sentiment analysis (polarity score)
df["sentiment"] = df["text"].apply(lambda x: TextBlob(x).sentiment.polarity)

# Convert score → label (optional but useful)
df["label"] = df["sentiment"].apply(
    lambda x: "Positive" if x > 0 else ("Negative" if x < 0 else "Neutral")
)

# Print results
print(df[["text", "sentiment", "label"]])