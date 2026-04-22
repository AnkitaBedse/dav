import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("AirPassengers.csv")

# Convert to datetime and set index
df["Month"] = pd.to_datetime(df["Month"])
df.set_index("Month", inplace=True)

# Apply ARIMA model
model = ARIMA(df["#Passengers"], order=(1,1,1))
model_fit = model.fit()

# Forecast next 5 values
forecast = model_fit.forecast(steps=5)

# Plot results
plt.plot(df["#Passengers"], label="Original")
plt.plot(forecast, label="Forecast")
plt.legend()
plt.show()