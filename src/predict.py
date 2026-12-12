import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"


# Load saved model and preprocessing files
model = joblib.load(MODEL_DIR / "best_model.pkl")

scaler = joblib.load(MODEL_DIR / "scaler.pkl")

features = joblib.load(MODEL_DIR / "features.pkl")


# Load model information
with open(MODEL_DIR / "model_info.json", "r") as file:
    model_info = json.load(file)

threshold = model_info["threshold"]


# Validate input
def validate_input(data):

    if data.empty:
        raise ValueError("No transactions provided.")

    missing = []

    for feature in features:
        if feature not in data.columns:
            missing.append(feature)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    data = data[features].copy()

    data = data.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Input contains missing or invalid values.")

    return data


# Preprocess transactions
def preprocess_input(data):

    data = validate_input(data)

    columns = ["Time", "Amount"]

    data[columns] = scaler.transform(data[columns])

    return data


# Predict multiple transactions
def predict_transactions(data):

    processed_data = preprocess_input(data)

    probabilities = model.predict_proba(processed_data)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    results = data.copy()

    results["Fraud_Score"] = probabilities

    results["Prediction"] = predictions

    results["Status"] = results["Prediction"].map({
        0: "Legitimate",
        1: "Fraudulent"
    })

    return results


# Predict single transaction
def predict_single(transaction):

    data = pd.DataFrame([transaction])

    result = predict_transactions(data)

    return {
        "prediction": int(result.iloc[0]["Prediction"]),
        "fraud_score": float(result.iloc[0]["Fraud_Score"]),
        "status": result.iloc[0]["Status"]
    }


# Predict transactions from CSV
def predict_csv(file_path):

    data = pd.read_csv(file_path)

    results = predict_transactions(data)

    return results


# Test prediction module
if __name__ == "__main__":

    df = pd.read_csv(
        BASE_DIR / "dataset" / "creditcard.csv"
    )

    # Select sample transactions
    legitimate = df[df["Class"] == 0].head(5)

    fraud = df[df["Class"] == 1].head(5)

    sample = pd.concat(
        [legitimate, fraud],
        ignore_index=True
    )

    # Make predictions
    results = predict_transactions(sample)

    print("\nSelected Model:", model_info["model_name"])

    print("\nPrediction Results:")

    print(
        results[
            ["Amount", "Class", "Fraud_Score",
             "Prediction", "Status"]
        ].to_string(index=False)
    )

    # Save results
    results.to_csv(
        BASE_DIR / "dataset" / "prediction_results.csv",
        index=False
    )

    print("\nPrediction Results Saved Successfully!")