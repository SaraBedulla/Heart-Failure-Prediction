Heart Disease Prediction Project
Overview

This project aims to predict the presence of heart disease using patient data. The dataset contains features such as age, sex, chest pain type, resting blood pressure, cholesterol, and exercise-induced conditions. Multiple machine learning models were applied, including Logistic Regression, Decision Tree, and Naive Bayes, to evaluate their predictive performance.

Dataset
Source: Kaggle (Heart Disease Dataset)
Features:
Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope
Target:
HeartDisease (0 = No, 1 = Yes)
Methodology
Data Preprocessing
Categorical features were one-hot encoded.
No scaling was applied as tree-based methods and Logistic Regression handle raw numeric features reasonably.
Modeling
Logistic Regression with L2 regularization and class balancing.
Decision Tree Classifier for interpretable rules.
Gaussian Naive Bayes for probabilistic predictions.
Evaluation
Train/Test split (80/20).
5-fold stratified cross-validation on training set.
Metrics: Accuracy, Precision, Recall, Confusion Matrices.
Visualization
Confusion matrices plotted as heatmaps.
Decision tree visualized for interpretability.
Feature coefficients for logistic regression analyzed.
Results
Logistic Regression achieved high accuracy and balanced precision/recall.
Cross-validation confirmed model robustness with low variance.
Decision Tree provides interpretable rules but may overfit without pruning.
Naive Bayes performed reasonably, but assumptions of feature independence may limit accuracy.
Key predictive features include ChestPainType, MaxHR, and ExerciseAngina.
Files
Handzone3.py – Main Python script with all models and evaluations.
heart.csv – Dataset used.
observations.txt – Summary of metrics, coefficients, and confusion matrices.
README.md – Project overview and instructions.
How to Run

Install required Python libraries:

pip install pandas scikit-learn matplotlib seaborn
Place heart.csv in the same directory as the script.

Run the script:

python Handzone3.py
Check observations.txt for summary metrics and feature analysis.
Confusion matrices and decision tree plots will appear during runtime.
Insights
Logistic Regression is robust and interpretable, suitable for clinical insights.
Decision Tree provides simple rules but may overfit.
Regularization and cross-validation improve reliability.
Misclassifications mostly occur for borderline cases, suggesting additional patient features could improve predictions.
