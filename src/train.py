import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score
)

# Load original training dataset
X_train = joblib.load("dataset/X_train.pkl")
y_train = joblib.load("dataset/y_train.pkl")

# Load testing dataset
X_test = joblib.load("dataset/X_test.pkl")
y_test = joblib.load("dataset/y_test.pkl")

# Load SMOTE dataset
X_smote = joblib.load("dataset/X_train_smote.pkl")
y_smote = joblib.load("dataset/y_train_smote.pkl")


# Model 1: Basic Logistic Regression
model1 = LogisticRegression(max_iter=1000, random_state=42)

model1.fit(X_train, y_train)

print("Basic Logistic Regression Trained")


# Model 2: Weighted Logistic Regression
model2 = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)

model2.fit(X_train, y_train)

print("Weighted Logistic Regression Trained")


# Model 3: SMOTE Logistic Regression
model3 = LogisticRegression(max_iter=1000, random_state=42)

model3.fit(X_smote, y_smote)

print("SMOTE Logistic Regression Trained")


# Evaluation function
def evaluate_model(model, name):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    ap = average_precision_score(y_test, y_prob)

    print("\n", name)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Average Precision:", ap)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Average Precision": ap
    }


# Evaluate models
result1 = evaluate_model(
    model1, "Basic Logistic Regression"
)

result2 = evaluate_model(
    model2, "Weighted Logistic Regression"
)

result3 = evaluate_model(
    model3, "SMOTE Logistic Regression"
)


# Compare results
results = pd.DataFrame([result1, result2, result3])

print("\nModel Comparison:")
print(results.to_string(index=False))

# Save results
results.to_csv("models/logistic_regression_results.csv", index=False)

# Save trained models
joblib.dump(model1, "models/logistic_basic.pkl")
joblib.dump(model2, "models/logistic_weighted.pkl")
joblib.dump(model3, "models/logistic_smote.pkl")

print("\nAll Logistic Regression Models Saved Successfully!")