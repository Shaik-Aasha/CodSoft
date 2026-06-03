# =========================================================
# CREDIT CARD FRAUD DETECTION USING MACHINE LEARNING
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Evaluation Metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# LOAD DATASET
# =========================

# Replace the path with your dataset location
df = pd.read_csv(r"C:\Users\GCV\Downloads\archive.zip")

# =========================
# DISPLAY DATASET
# =========================

print("===================================")
print("FIRST 5 ROWS OF DATASET")
print("===================================")

print(df.head())

# =========================
# DATASET INFORMATION
# =========================

print("\n===================================")
print("DATASET INFORMATION")
print("===================================")

print(df.info())

# =========================
# CHECK MISSING VALUES
# =========================

print("\n===================================")
print("MISSING VALUES")
print("===================================")

print(df.isnull().sum())

# =========================
# CHECK FRAUD / LEGIT COUNTS
# =========================

print("\n===================================")
print("TRANSACTION COUNTS")
print("===================================")

print(df['Class'].value_counts())

# =========================
# FEATURE SCALING
# =========================

# Scale Amount Column
scaler = StandardScaler()

df['Amount'] = scaler.fit_transform(
    df['Amount'].values.reshape(-1, 1)
)

# =========================
# SPLIT FEATURES AND TARGET
# =========================

X = df.drop('Class', axis=1)

y = df['Class']

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================================================
# MODEL 1 : LOGISTIC REGRESSION
# =========================================================

print("\n===================================")
print("LOGISTIC REGRESSION MODEL")
print("===================================")

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

# Accuracy
lr_accuracy = accuracy_score(y_test, lr_predictions)

print("Accuracy:", lr_accuracy)

# Classification Report
print("\nClassification Report:\n")

print(classification_report(
    y_test,
    lr_predictions,
    zero_division=0
))

# Confusion Matrix
print("Confusion Matrix:\n")

print(confusion_matrix(y_test, lr_predictions))

# =========================================================
# MODEL 2 : DECISION TREE
# =========================================================

print("\n===================================")
print("DECISION TREE MODEL")
print("===================================")

dt_model = DecisionTreeClassifier(
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)

# Accuracy
dt_accuracy = accuracy_score(y_test, dt_predictions)

print("Accuracy:", dt_accuracy)

# Classification Report
print("\nClassification Report:\n")

print(classification_report(
    y_test,
    dt_predictions,
    zero_division=0
))

# Confusion Matrix
print("Confusion Matrix:\n")

print(confusion_matrix(y_test, dt_predictions))

# =========================================================
# MODEL 3 : RANDOM FOREST
# =========================================================

print("\n===================================")
print("RANDOM FOREST MODEL")
print("===================================")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("Accuracy:", rf_accuracy)

# Classification Report
print("\nClassification Report:\n")

print(classification_report(
    y_test,
    rf_predictions,
    zero_division=0
))

# Confusion Matrix
print("Confusion Matrix:\n")

print(confusion_matrix(y_test, rf_predictions))

# =========================================================
# COMPARE MODEL ACCURACY
# =========================================================

print("\n===================================")
print("MODEL ACCURACY COMPARISON")
print("===================================")

print("Logistic Regression Accuracy :", lr_accuracy)
print("Decision Tree Accuracy       :", dt_accuracy)
print("Random Forest Accuracy       :", rf_accuracy)

# =========================================================
# PREDICT NEW TRANSACTION
# =========================================================

print("\n===================================")
print("NEW TRANSACTION PREDICTION")
print("===================================")

# Take One Sample Transaction
sample_transaction = X.iloc[0:1]

# Predict Using Random Forest
prediction = rf_model.predict(sample_transaction)

# Display Result
if prediction[0] == 0:
    print("Legitimate Transaction")
else:
    print("Fraudulent Transaction")

# =========================================================
# END OF PROJECT
# =========================================================