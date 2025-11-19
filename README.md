# Telco Customer Churn Prediction

This project demonstrates a complete end-to-end machine learning
workflow for predicting customer churn using the Telco Customer Churn
dataset. It is designed to showcase practical skills in data cleaning,
feature engineering, model development, handling imbalanced data,
tuning, and evaluation.

## Purpose

The goal is to build a model that identifies customers at risk of
churning. The project illustrates the full workflow from raw data to a
deployed model pipeline, including:

-   Data inspection and cleaning
-   One-hot encoding and scaling
-   Handling class imbalance with SMOTE
-   Comparing multiple ML models
-   Hyperparameter tuning
-   Evaluation with F2-score, recall, ROC, and PR curves
-   Feature importance
-   Saving the final model

## Technologies

-   Python
-   pandas, numpy
-   scikit-learn
-   imbalanced-learn (SMOTE)
-   xgboost
-   joblib
-   matplotlib, seaborn

## Project Structure

    project/
    ├── data/
    │   └── raw
    │        └── WA_Fn-UseC_-Telco-Customer-Churn.csv
    ├── notebooks/
    │   └── telco_churn_modeling.ipynb   
    ├── models/
    │   └── final_logreg_pipeline.pkl    
    ├── figures/
    │   ├── confusion_matrix.png
    │   ├── roc_curve.png
    │   ├── pr_curve.png
    │   └── feature_importance.png
    └── README.md

## Data

Dataset source:
IBM Sample Data -- Telco Customer Churn

## Workflow Overview

### 1. Data Loading and Inspection

-   Check missing values
-   Explore churn distribution
-   Convert TotalCharges to numeric

### 2. Feature Engineering

-   Drop irrelevant columns
-   One-hot encode categorical variables
-   Scale numerical features

### 3. Class Imbalance Handling

-   Use SMOTE to oversample minority class

### 4. Model Training and Comparison

Evaluated models:
- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost

Metrics used:
- F2-score (primary)
- Recall
- Accuracy

### 5. Hyperparameter Tuning

-   Logistic Regression optimized with GridSearchCV

### 6. Evaluation

Includes:
- Confusion matrix
- Classification report
- ROC curve + AUC
- Precision-Recall curve
- Feature importance

### 7. Model Export

The best pipeline (preprocessing + model) is saved with joblib for
direct reuse.

## Results

Highlights:
- Strong recall performance
- Stable F2-score
- Interpretable feature importance
- Deployment-ready pipeline

Figures located in `figures/`.

## How to Run

Install dependencies:

    pip install -r requirements.txt

Run the notebook:

    notebooks/telco_notebook.ipynb

## Visualizations

### Confusion Matrix
Shows how the model misclassifies each class and provides a clear overview of classification errors.  
![Confusion Matrix](figures/confusion_matrix.png)

### ROC Curve
Illustrates the model’s ability to distinguish between churn and non-churn across all possible decision thresholds.  
![ROC Curve](figures/roc_curve.png)

### Precision–Recall Curve
Highlights the trade-off between precision and recall, which is particularly important for imbalanced datasets.  
![Precision-Recall](figures/pr_curve.png)

### Feature Importance
Displays which features have the greatest influence on the tuned logistic regression model’s predictions.  
![Feature Importance](figures/feature_importance.png)
