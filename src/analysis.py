import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# Basic information
print("First 5 transactions:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Duplicate values
print("\nDuplicate Transactions:")
print(df.duplicated().sum())

# Class distribution
print("\nClass Distribution:")
print(df["Class"].value_counts())

print("\nClass Percentage:")
print(df["Class"].value_counts(normalize=True) * 100)

# Class distribution graph
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Class")
plt.title("Transaction Class Distribution")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.show()

# Logarithmic class distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Class")
plt.yscale("log")
plt.title("Transaction Distribution - Log Scale")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.show()

# Separate legitimate and fraudulent transactions
legitimate = df[df["Class"] == 0]
fraud = df[df["Class"] == 1]

print("\nLegitimate Transaction Statistics:")
print(legitimate["Amount"].describe())

print("\nFraudulent Transaction Statistics:")
print(fraud["Amount"].describe())

print("\nAverage Legitimate Transaction Amount:")
print(legitimate["Amount"].mean())

print("\nAverage Fraudulent Transaction Amount:")
print(fraud["Amount"].mean())

# Transaction amount comparison
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Class", y="Amount", showfliers=False)
plt.title("Transaction Amount Comparison")
plt.xlabel("Transaction Class")
plt.ylabel("Transaction Amount")
plt.tight_layout()
plt.show()

# Correlation analysis
correlation = df.corr()

print("\nFeature Correlation with Class:")
print(correlation["Class"].sort_values(ascending=False))

# Correlation heatmap
plt.figure(figsize=(15, 12))
sns.heatmap(correlation, cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()