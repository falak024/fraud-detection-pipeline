# FraudShield AI

A machine learning pipeline for detecting fraudulent credit card transactions using supervised learning techniques. The project addresses class imbalance with SMOTE and compares multiple classification models.

## Features
- Exploratory Data Analysis (EDA)
- SMOTE for class imbalance
- Logistic Regression
- Random Forest
- Hyperparameter tuning (GridSearchCV)
- Evaluation using Precision, Recall, F1-Score, ROC-AUC and Confusion Matrix
- Visualization plots for better analysis

## Tech Stack
Python • Pandas • NumPy • Scikit-learn • Imbalanced-learn(SMOTE) • Matplotlib • Seaborn

## Dataset
This project uses Credit Card Fraud Detection dataset from Kaggle. 

## Run
pip install -r requirements.txt
python main.py

## Model Evaluation
-Precision, Recall, F1-Score, ROC-AUC Score

## Results

### Confusion Matrix
![Confusion Matrix](plots/confusion_matrix.png)

### Correlation Heatmap
![Correlation Heatmap](plots/correlation_heatmap.png)

## Future Improvements
- XGBoost and LightGBM
- SHAP Explainability
- Streamlit/Flask Deployment
- Real-time Prediction API

## Author
    Falak
    B.Tech (CSE-DATA SCIENCE)