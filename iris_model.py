
# ==========================================
# CodeAlpha Internship Project
# Iris Flower Classification
# Step 5: Machine Learning Model
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Load dataset
df = pd.read_csv("Iris.csv")

print("IRIS FLOWER CLASSIFICATION")
print("==========================")

# 2. Separate input and output
X = df.drop(["Id", "Species"], axis=1)
y = df["Species"]

# 3. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Create machine learning model
model = LogisticRegression(max_iter=200)

# 6. Train the model
model.fit(X_train_scaled, y_train)

# 7. Predict test data
y_pred = model.predict(X_test_scaled)

# 8. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

# 9. Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 11. Completion message
print("\n===================================")
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("===================================")
