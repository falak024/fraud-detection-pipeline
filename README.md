# FraudShield AI

A machine learning pipeline for detecting fraudulent credit card transactions using supervised learning techniques. The project addresses class imbalance with SMOTE and compares multiple classification models.

## Features
- Data preprocessing and scaling
- SMOTE for class imbalance
- Logistic Regression
- Random Forest
- Hyperparameter tuning (GridSearchCV)
- Evaluation using Precision, Recall, F1-Score, ROC-AUC and Confusion Matrix

## Tech Stack
Python • Pandas • NumPy • Scikit-learn • Imbalanced-learn • Matplotlib • Seaborn

## Dataset
This project uses Credit Card Fraud Detection dataset from Kaggle. 

## Run
```bash
pip install -r requirements.txt
python main.py
```

## Future Improvements
- XGBoost
- SHAP Explainability
- Streamlit/Flask Deployment