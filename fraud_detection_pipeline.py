"""
FraudShield AI
Credit Card Fraud Detection Pipeline

Author: Falak
Technologies: Python, Scikit-learn, SMOTE, Random Forest
"""

import pandas as pd
import numpy as np
import os
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from imblearn.over_sampling import SMOTE

start = time.time()

os.makedirs("plots", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("="*60)
print("        FraudShield AI")
print(" Credit Card Fraud Detection Pipeline")
print("="*60)
print("\nLoading Dataset...")

# Load Dataset
df = pd.read_csv("creditcard.csv")
print("Dataset Shape:", df.shape)
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())
print("\nDataset Loaded Successfully!\n")

# Class Distribution
plt.figure(figsize=(5,4))
sns.countplot(x="Class", data=df)
plt.title("Fraud vs Non-Fraud")
plt.savefig("plots/class_distribution.png")
plt.close()

# Amount Distribution
plt.figure(figsize=(6,4))
sns.histplot(df["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.savefig("plots/amount_distribution.png")
plt.close()

plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("plots/correlation_heatmap.png")
plt.close()

# Features & Target
X = df.drop("Class", axis=1)
y = df["Class"]

# Scale Amount column
scaler = StandardScaler()
X["Amount"] = scaler.fit_transform(X[["Amount"]])

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nBefore SMOTE:")
print(y_train.value_counts())

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# ---------------- Logistic Regression ----------------

print("\n===== Logistic Regression =====")

lr = LogisticRegression(
    max_iter=3000,
    solver="liblinear",
    random_state=42
)

lr.fit(X_train_smote, y_train_smote)

pred_lr = lr.predict(X_test)

prob_lr = lr.predict_proba(X_test)[:,1]

print(classification_report(y_test, pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, prob_lr))

# ---------------- Random Forest ----------------

print("\n===== Random Forest =====")

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_smote, y_train_smote)

pred_rf = rf.predict(X_test)

prob_rf = rf.predict_proba(X_test)[:,1]

print(classification_report(y_test, pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, prob_rf))

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred_rf))
ConfusionMatrixDisplay.from_predictions(y_test, pred_rf)
plt.savefig("plots/confusion_matrix.png")
plt.close()

#  Hyperparameter Tuning

print("\nRunning GridSearchCV...")

params = {
    "n_estimators":[100,200],
    "max_depth":[5,10,None],
    "min_samples_split":[2,5]
}

grid = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=params,
    n_iter=5,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
    verbose=2
)

grid.fit(X_train_smote,y_train_smote)

print("\nBest Parameters:")
print(grid.best_params_)

best_model = grid.best_estimator_

pred_best = best_model.predict(X_test)
prob_best = best_model.predict_proba(X_test)[:,1]

ConfusionMatrixDisplay.from_predictions(y_test, pred_best)
plt.savefig("plots/best_confusion_matrix.png")
plt.close()

print("\n===== Tuned Random Forest =====")
print(classification_report(y_test,pred_best))
print("ROC-AUC:",roc_auc_score(y_test,prob_best))

RocCurveDisplay.from_estimator(best_model, X_test, y_test)
plt.savefig("plots/roc_curve.png")
plt.close()

importance = pd.Series(
    best_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(10,6))
importance.head(10).plot(kind="bar")
plt.title("Top 10 Feature Importance")
plt.tight_layout()
plt.savefig("plots/feature_importance.png")
plt.close()

joblib.dump(best_model, "models/fraud_model.pkl")
print("\nBest model saved successfully!")

print("\nExecution Time: {:.2f} seconds".format(time.time()-start))

print("="*60)
print("FraudShield AI completed successfully!")
print("="*60)