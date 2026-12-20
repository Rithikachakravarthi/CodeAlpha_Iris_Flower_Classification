
# CodeAlpha - Iris Flower Classification
# Step 6: Predict New Flower Species

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("Iris.csv")

# Prepare input and output
X = df.drop(["Id", "Species"], axis=1)
y = df["Species"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train_scaled, y_train)

# Get flower measurements
print("IRIS FLOWER SPECIES PREDICTION")
print("==============================")

sepal_length = float(input("Enter Sepal Length (cm): "))
sepal_width = float(input("Enter Sepal Width (cm): "))
petal_length = float(input("Enter Petal Length (cm): "))
petal_width = float(input("Enter Petal Width (cm): "))

# Prepare new flower data
new_flower = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=X.columns
)

# Scale input and predict
new_flower_scaled = scaler.transform(new_flower)
prediction = model.predict(new_flower_scaled)

# Display result
print("\nPredicted Flower Species:", prediction[0])
print("\nPrediction completed successfully!")
