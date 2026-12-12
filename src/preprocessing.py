import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

print("Original Dataset Shape:", df.shape)

# Remove duplicates and missing values
df = df.drop_duplicates()
df = df.dropna()

print("Cleaned Dataset Shape:", df.shape)

# Separate input features and target variable
X = df.drop("Class", axis=1)
y = df["Class"]

print("\nInput Features Shape:", X.shape)
print("Target Variable Shape:", y.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Class distribution
print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())

# Feature scaling
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

columns = ["Time", "Amount"]

X_train[columns] = scaler.fit_transform(X_train[columns])
X_test[columns] = scaler.transform(X_test[columns])

print("\nScaled Training Data:")
print(X_train.head())

# Save processed datasets
joblib.dump(X_train, "dataset/X_train.pkl")
joblib.dump(X_test, "dataset/X_test.pkl")
joblib.dump(y_train, "dataset/y_train.pkl")
joblib.dump(y_test, "dataset/y_test.pkl")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nPreprocessing Completed Successfully!")