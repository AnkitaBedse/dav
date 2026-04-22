import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Data
df = pd.DataFrame({'x': range(10), 'y': range(10, 20)})

# 1. Matplotlib
plt.figure()
plt.plot(df["x"], df["y"])
plt.title("Line Plot - Matplotlib")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# 2. Seaborn
sns.set_theme()
sns.scatterplot(data=df, x="x", y="y")
plt.title("Scatter Plot - Seaborn")
plt.show()

# 3. Seaborn Histogram (ADDED)
plt.figure()
sns.histplot(data=df, x="y", kde=True)
plt.title("Histogram - Seaborn")
plt.xlabel("Y values")
plt.ylabel("Frequency")
plt.show()

# 3. Plotly
fig = px.scatter(df, x="x", y="y", title="Scatter Plot - Plotly")
fig.show()