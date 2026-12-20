
# CodeAlpha - Iris Flower Classification
# Step 7: Save Trained Model

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("Iris.csv")

# Separate input and output
X = df.drop(["Id", "Species"], axis=1)
y = df["Species"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train the model
model = LogisticRegression(max_iter=200)
model.fit(X_train_scaled, y_train)

# Save model and scaler
joblib.dump(model, "iris_model.pkl")
joblib.dump(scaler, "iris_scaler.pkl")

print("===================================")
print("MODEL SAVED SUCCESSFULLY!")
print("===================================")
print("1. iris_model.pkl")
print("2. iris_scaler.pkl")
