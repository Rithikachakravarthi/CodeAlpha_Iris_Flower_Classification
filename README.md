
# Iris Flower Classification

## CodeAlpha Data Science Internship - Project 1

### 1. Project Overview
Iris Flower Classification is a machine learning project that predicts the species of an Iris flower based on its sepal and petal measurements.

The model classifies flowers into three species:
- Iris-setosa
- Iris-versicolor
- Iris-virginica

### 2. Project Objective
The main objective is to build a machine learning classification model that predicts the correct Iris flower species using four measurements.

### 3. Dataset Information
The Iris dataset contains 150 records and 6 columns.

Features used:
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

Target column:
- Species

The dataset contains three flower species, with 50 records for each species.

### 4. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

### 5. Machine Learning Algorithm
Logistic Regression is used to classify Iris flower species.

The dataset is divided into:
- 80% Training data
- 20% Testing data

StandardScaler is used for feature scaling.

### 6. Model Performance
The trained model achieved:

**Accuracy: 93.33%**

The model correctly predicted 28 out of 30 test records.

### 7. Data Visualization
The project includes:
- Species Count Chart
- Sepal Length Comparison
- Petal Length Comparison
- Correlation Heatmap

### 8. Project Files
- Iris.csv - Dataset
- iris_classification.py - Dataset exploration
- iris_visualization.py - Data visualization
- iris_model.py - Model training and evaluation
- iris_prediction.py - Predict a new flower species
- save_model.py - Save the trained model
- iris_model.pkl - Saved machine learning model
- iris_scaler.pkl - Saved feature scaler

### 9. How to Run the Project

Install the required libraries:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Run the dataset exploration:

```bash
python iris_classification.py
```

Run the visualizations:

```bash
python iris_visualization.py
```

Train and evaluate the model:

```bash
python iris_model.py
```

Predict a flower species:

```bash
python iris_prediction.py
```

Save the trained model:

```bash
python save_model.py
```

### 10. Conclusion
The Iris Flower Classification project successfully demonstrates how machine learning can classify flower species using sepal and petal measurements.

The Logistic Regression model achieved 93.33% accuracy on the test dataset.

This project helped demonstrate data exploration, visualization, preprocessing, model training, evaluation, and prediction using Python.
