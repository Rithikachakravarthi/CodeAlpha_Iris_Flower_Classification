

# CodeAlpha - Iris Flower Classification
# Step 4: Data Visualization

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Iris.csv")

# Set graph style
sns.set_style("whitegrid")

# Different colours for each flower species
colors = ["#66C2A5", "#FC8D62", "#8DA0CB"]

# 1. Species Count Chart
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Species",
    hue="Species",
    palette=colors,
    legend=False
)

plt.title("Number of Iris Flowers by Species", fontsize=15)
plt.xlabel("Flower Species")
plt.ylabel("Number of Flowers")
plt.tight_layout()
plt.savefig("species_count.png", dpi=300)
plt.show()


# 2. Sepal Length Comparison
plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Species",
    y="SepalLengthCm",
    hue="Species",
    palette=colors,
    legend=False
)

plt.title("Sepal Length Comparison", fontsize=15)
plt.xlabel("Flower Species")
plt.ylabel("Sepal Length (cm)")
plt.tight_layout()
plt.savefig("sepal_comparison.png", dpi=300)
plt.show()


# 3. Petal Length Comparison
plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Species",
    y="PetalLengthCm",
    hue="Species",
    palette=colors,
    legend=False
)

plt.title("Petal Length Comparison", fontsize=15)
plt.xlabel("Flower Species")
plt.ylabel("Petal Length (cm)")
plt.tight_layout()
plt.savefig("petal_comparison.png", dpi=300)
plt.show()


# 4. Correlation Heatmap
plt.figure(figsize=(9, 6))

numeric_data = df.drop(columns=["Id", "Species"])

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Iris Dataset Correlation Heatmap", fontsize=15)
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300)
plt.show()


print("\n===================================")
print("ALL VISUALIZATIONS CREATED SUCCESSFULLY!")
print("===================================")
print("1. species_count.png")
print("2. sepal_comparison.png")
print("3. petal_comparison.png")
print("4. correlation_heatmap.png")
