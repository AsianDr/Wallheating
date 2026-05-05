import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("final_results.csv")

print("Average mean temperature:", df["mean_temp"].mean())
print("Average std temperature:", df["std_temp"].mean())

print("Buildings >=50% above 18°C:",
      (df["pct_above_18"] >= 50).sum())

print("Buildings >=50% below 15°C:",
      (df["pct_below_15"] >= 50).sum())

plt.hist(df["mean_temp"], bins=40)
plt.xlabel("Mean Temperature")
plt.ylabel("Number of Buildings")
plt.title("Distribution of Mean Temperatures")
plt.show()