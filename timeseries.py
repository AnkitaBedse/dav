# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.seasonal import seasonal_decompose

# -----------------------------
# Step 1: Load Dataset
# -----------------------------

df = pd.read_csv("AirPassengers.csv")

print(df.head())

# -----------------------------
# Step 2: Data Preprocessing
# -----------------------------

# Convert 'Month' column to datetime
df['Month'] = pd.to_datetime(df['Month'])

# Set as index
df.set_index('Month', inplace=True)


print(df.info())

# -----------------------------
# Step 3: Visualize Time Series
# -----------------------------

plt.figure(figsize=(10,5))
plt.plot(df['#Passengers'], label='Passengers')
plt.title("Time Series Plot")
plt.xlabel("Date")
plt.ylabel("Number of Passengers")
plt.legend()
plt.show()

# -----------------------------
# Step 4: Decompose Time Series
# -----------------------------

result = seasonal_decompose(df['#Passengers'], model='additive', period=12)

# Plot decomposition
result.plot()
plt.show()