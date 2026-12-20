
# CodeAlpha - Iris Flower Classification

import pandas as pd

# Load dataset
df = pd.read_csv("Iris.csv")

# Display first five records
print("IRIS FLOWER DATASET")
print("===================")

print("\nFirst 5 records:")
print(df.head())

# Dataset information
print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Display flower species
print("\nFlower species:")
print(df["Species"].unique())

# Display dataset statistics
print("\nStatistical information:")
print(df.describe())
