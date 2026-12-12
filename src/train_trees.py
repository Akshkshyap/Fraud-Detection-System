import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

# Load datasets
X_train = joblib.load("dataset/X_train.pkl")
y_train = joblib.load("dataset/y_train.pkl")

X_test = joblib.load("dataset/X_test.pkl")
y_test = joblib.load("dataset/y_test.pkl")

X_smote = joblib.load("dataset/X_train_smote.pkl")
y_smote = joblib.load("dataset/y_train_smote.pkl")


# Model 4: Decision Tree
model4 = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

model4.fit(X_train, y_train)

print("Decision Tree Trained")


# Model 5: Weighted Decision Tree
model5 = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42
)

model5.fit(X_train, y_train)

print("Weighted Decision Tree Trained")


# Model 6: Random Forest
model6 = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model6.fit(X_train, y_train)

print("Random Forest Trained")


# Model 7: Weighted Random Forest
model7 = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model7.fit(X_train, y_train)

print("Weighted Random Forest Trained")


# Model 8: SMOTE Random Forest
model8 = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model8.fit(X_smote, y_smote)

print("SMOTE Random Forest Trained")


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

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Average Precision": ap
    }


# Evaluate all models
result4 = evaluate_model(
    model4, "Decision Tree"
)

result5 = evaluate_model(
    model5, "Weighted Decision Tree"
)

result6 = evaluate_model(
    model6, "Random Forest"
)

result7 = evaluate_model(
    model7, "Weighted Random Forest"
)

result8 = evaluate_model(
    model8, "SMOTE Random Forest"
)


# Model comparison
results = pd.DataFrame([
    result4,
    result5,
    result6,
    result7,
    result8
])

print("\nModel Comparison:")
print(results.to_string(index=False))

results.to_csv(
    "models/tree_results.csv",
    index=False
)


# Save trained models
joblib.dump(model4, "models/decision_tree.pkl")
joblib.dump(model5, "models/decision_tree_weighted.pkl")

joblib.dump(model6, "models/random_forest.pkl")
joblib.dump(model7, "models/random_forest_weighted.pkl")
joblib.dump(model8, "models/random_forest_smote.pkl")

print("\nAll Tree Models Saved Successfully!")


# Feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model6.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(importance.head(10))

importance.to_csv(
    "models/feature_importance.csv",
    index=False
)


# Feature importance visualization
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features - Random Forest")
plt.tight_layout()
plt.show()