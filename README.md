# Linear Regression - Ecommerce Customers Prediction

## Project Overview

This project demonstrates the implementation of Multiple Linear Regression using Python and Scikit-Learn. The model predicts a customer's yearly spending amount based on various customer behavior metrics collected from an e-commerce platform.

## Dataset

**Dataset Name:** Ecommerce Customers Dataset

**Source (Kaggle):**
https://www.kaggle.com/datasets/kolawale/focusing-on-mobile-app-or-website

The dataset contains customer information such as:

* Avg. Session Length
* Time on App
  
* Yearly Amount Spent (Target Variable)

## Problem Statement

An e-commerce company wants to determine which customer-related factors most influence yearly spending. Using Linear Regression, we predict the amount a customer is likely to spend annually.

## Technologies Used

* Python
* Pandas
* Matplotlib
* Seaborn
* Scikit-Learn
* Jupyter Notebook

## Project Workflow

### 1. Import Libraries

```python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
```

### 2. Load Dataset

```python
df = pd.read_csv("Ecommerce Customers.csv")
```

### 3. Data Exploration

* View dataset using `head()`
* Check data types using `info()`
* Generate statistical summary using `describe()`

### 4. Feature Selection

Input Features:

```python
X = df[[
    "Time on App",
    "Time on Website",
    "Avg. Session Length",
    "Length of Membership"
]]
```

Target Variable:

```python
y = df["Yearly Amount Spent"]
```

### 5. Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)
```

### 6. Train Linear Regression Model

```python
from sklearn.linear_model import LinearRegression

ln = LinearRegression()
ln.fit(X_train, y_train)
```

### 7. Model Coefficients

```python
ln.coef_
```

A coefficient table is created to understand the impact of each feature on yearly spending.

### 8. Predictions

```python
predictions = ln.predict(X_test)
```

### 9. Model Evaluation

```python
from sklearn.metrics import mean_absolute_error

error = mean_absolute_error(y_test, predictions)
print(error)
```

Evaluation Metric Used:

* Mean Absolute Error (MAE)

## Results

The Linear Regression model successfully predicts customer yearly spending based on user engagement metrics and membership duration.

The coefficient analysis helps identify which features have the strongest influence on customer spending behavior.

## Project Structure

```text
Linear-Regression-Ecommerce/
│
├── Linear Regression.ipynb
├── Ecommerce Customers.csv
├── README.md
└── requirements.txt
```

## Requirements

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```



## Learning Outcomes

* Understanding Multiple Linear Regression
* Data preprocessing and feature selection
* Model training and prediction
* Performance evaluation using MAE
* Interpretation of model coefficients

## Author

A. Srikari

Machine Learning & AI Enthusiast
