import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


# Combine previous model results
logistic_results = pd.read_csv(
    "models/logistic_regression_results.csv"
)

tree_results = pd.read_csv(
    "models/tree_results.csv"
)

results = pd.concat(
    [logistic_results, tree_results],
    ignore_index=True
)

print("\nComplete Model Comparison:")
print(results.to_string(index=False))


# Load trained models
models = {
    "Basic Logistic Regression":
        joblib.load("models/logistic_basic.pkl"),

    "Weighted Logistic Regression":
        joblib.load("models/logistic_weighted.pkl"),

    "SMOTE Logistic Regression":
        joblib.load("models/logistic_smote.pkl"),

    "Decision Tree":
        joblib.load("models/decision_tree.pkl"),

    "Weighted Decision Tree":
        joblib.load("models/decision_tree_weighted.pkl"),

    "Random Forest":
        joblib.load("models/random_forest.pkl"),

    "Weighted Random Forest":
        joblib.load("models/random_forest_weighted.pkl"),

    "SMOTE Random Forest":
        joblib.load("models/random_forest_smote.pkl")
}


# Load testing dataset
X_test = joblib.load("dataset/X_test.pkl")
y_test = joblib.load("dataset/y_test.pkl")


# Rank models by F1 Score
results = results.sort_values(
    by="F1 Score",
    ascending=False
)

results.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nRanked Model Comparison:")
print(results.to_string(index=False))


# Best candidate model
best_model = results.iloc[0]

print("\nBest Candidate Model:")
print(best_model["Model"])

print("Accuracy:", best_model["Accuracy"])
print("Precision:", best_model["Precision"])
print("Recall:", best_model["Recall"])
print("F1 Score:", best_model["F1 Score"])
print("Average Precision:", best_model["Average Precision"])


# Compare performance metrics
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]

for metric in metrics:

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=results,
        x=metric,
        y="Model"
    )

    plt.title(f"Model Comparison - {metric}")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.show()


# Confusion matrices
fig, axes = plt.subplots(
    2, 4, figsize=(20, 10)
)

axes = axes.flatten()

for i, (name, model) in enumerate(models.items()):

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[i]
    )

    axes[i].set_title(name)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")

plt.tight_layout()
plt.show()


# ROC Curve
plt.figure(figsize=(12, 8))

for name, model in models.items():

    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_prob
    )

    auc_score = roc_auc_score(
        y_test,
        y_prob
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_score:.4f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.show()


# Precision-Recall Curve
plt.figure(figsize=(12, 8))

for name, model in models.items():

    y_prob = model.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        y_prob
    )

    ap = average_precision_score(
        y_test,
        y_prob
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP = {ap:.4f})"
    )

plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    label="Random Classifier Baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.tight_layout()
plt.show()


print("\nModel Evaluation Completed Successfully!")