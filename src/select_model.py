import pandas as pd
import joblib
import json

# Load model comparison results
results = pd.read_csv("models/model_comparison.csv")

print("Model Comparison:")
print(results.to_string(index=False))


# Select model with highest F1 Score
results = results.sort_values(
    by="F1 Score",
    ascending=False
)

best = results.iloc[0]

best_name = best["Model"]

print("\nSelected Model:", best_name)
print("Accuracy:", best["Accuracy"])
print("Precision:", best["Precision"])
print("Recall:", best["Recall"])
print("F1 Score:", best["F1 Score"])
print("Average Precision:", best["Average Precision"])


# Map model names to saved files
model_files = {
    "Basic Logistic Regression": "logistic_basic.pkl",
    "Weighted Logistic Regression": "logistic_weighted.pkl",
    "SMOTE Logistic Regression": "logistic_smote.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Weighted Decision Tree": "decision_tree_weighted.pkl",
    "Random Forest": "random_forest.pkl",
    "Weighted Random Forest": "random_forest_weighted.pkl",
    "SMOTE Random Forest": "random_forest_smote.pkl"
}


# Load selected model
model_path = "models/" + model_files[best_name]

best_model = joblib.load(model_path)


# Save selected model
joblib.dump(best_model, "models/best_model.pkl")

print("\nBest Model Saved Successfully!")


# Store model information
model_info = {
    "model_name": best_name,
    "accuracy": float(best["Accuracy"]),
    "precision": float(best["Precision"]),
    "recall": float(best["Recall"]),
    "f1_score": float(best["F1 Score"]),
    "average_precision": float(best["Average Precision"]),
    "threshold": 0.5,
    "evaluation_type": "Exploratory test-set comparison"
}


# Save model information
with open("models/model_info.json", "w") as file:
    json.dump(model_info, file, indent=4)

print("Model Information Saved Successfully!")


# Save feature names
X_train = joblib.load("dataset/X_train.pkl")

features = X_train.columns.tolist()

joblib.dump(features, "models/features.pkl")

print("Feature Names Saved Successfully!")

print("\nModel Selection Completed Successfully!")