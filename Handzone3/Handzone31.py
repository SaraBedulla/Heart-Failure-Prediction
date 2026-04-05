# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, classification_report

# Step 2: Load dataset
df = pd.read_csv('heart.csv')

# Step 3: Prepare features and target
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']

# Encode categorical columns using one-hot encoding
categorical_cols = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol',
                    'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope']
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Function to plot confusion matrix as heatmap
def plot_confusion_heatmap(y_true, y_pred, dataset_name, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'{model_name} - Confusion Matrix ({dataset_name})')
    plt.show()

# --------------------------
# Decision Tree
# --------------------------
dt = DecisionTreeClassifier(random_state=42, max_depth=3)
dt.fit(X_train, y_train)

# Plot the tree
plt.figure(figsize=(20,10))
plot_tree(dt, feature_names=X.columns, class_names=['No Heart Disease', 'Heart Disease'],
          filled=True, rounded=True, fontsize=10, proportion=True)
plt.show()

# Decision Tree Metrics
y_train_dt = dt.predict(X_train)
y_test_dt = dt.predict(X_test)
print("Decision Tree Performance:")
metrics_dt = {
    'Dataset': ['Training', 'Testing'],
    'Accuracy': [accuracy_score(y_train, y_train_dt), accuracy_score(y_test, y_test_dt)],
    'Precision': [precision_score(y_train, y_train_dt), precision_score(y_test, y_test_dt)],
    'Recall': [recall_score(y_train, y_train_dt), recall_score(y_test, y_test_dt)]
}
print(pd.DataFrame(metrics_dt))
plot_confusion_heatmap(y_test, y_test_dt, "Testing Set", "Decision Tree")

# --------------------------
# Logistic Regression
# --------------------------
logreg = LogisticRegression(C=1.0, solver='liblinear', class_weight='balanced', max_iter=1000)
logreg.fit(X_train, y_train)

y_train_lr = logreg.predict(X_train)
y_test_lr = logreg.predict(X_test)

print("\nLogistic Regression Performance:")
metrics_lr = {
    'Dataset': ['Training', 'Testing'],
    'Accuracy': [accuracy_score(y_train, y_train_lr), accuracy_score(y_test, y_test_lr)],
    'Precision': [precision_score(y_train, y_train_lr), precision_score(y_test, y_test_lr)],
    'Recall': [recall_score(y_train, y_train_lr), recall_score(y_test, y_test_lr)]
}
print(pd.DataFrame(metrics_lr))
plot_confusion_heatmap(y_test, y_test_lr, "Testing Set", "Logistic Regression")

# Feature coefficients
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': logreg.coef_[0]
}).sort_values(by='Coefficient', ascending=False)
print("\nTop Logistic Regression Coefficients:\n", coefficients.head(10))

# --------------------------
# Gaussian Naive Bayes
# --------------------------
gnb = GaussianNB()
gnb.fit(X_train, y_train)

y_train_nb = gnb.predict(X_train)
y_test_nb = gnb.predict(X_test)

print("\nGaussian Naive Bayes Performance:")
metrics_nb = {
    'Dataset': ['Training', 'Testing'],
    'Accuracy': [accuracy_score(y_train, y_train_nb), accuracy_score(y_test, y_test_nb)],
    'Precision': [precision_score(y_train, y_train_nb), precision_score(y_test, y_test_nb)],
    'Recall': [recall_score(y_train, y_train_nb), recall_score(y_test, y_test_nb)]
}
print(pd.DataFrame(metrics_nb))
plot_confusion_heatmap(y_test, y_test_nb, "Testing Set", "Gaussian Naive Bayes")

# --------------------------
# Cross-Validation for Logistic Regression
# --------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
accuracy_scores = cross_val_score(logreg, X_train, y_train, cv=cv, scoring='accuracy')
precision_scores = cross_val_score(logreg, X_train, y_train, cv=cv, scoring='precision')
recall_scores = cross_val_score(logreg, X_train, y_train, cv=cv, scoring='recall')

print("\nCross-Validation Metrics (Logistic Regression on Training Set):")
print(f"Accuracy: {accuracy_scores.mean():.3f} ± {accuracy_scores.std():.3f}")
print(f"Precision: {precision_scores.mean():.3f} ± {precision_scores.std():.3f}")
print(f"Recall: {recall_scores.mean():.3f} ± {recall_scores.std():.3f}")