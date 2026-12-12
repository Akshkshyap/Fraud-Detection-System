import joblib
import matplotlib.pyplot as plt

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from imblearn.over_sampling import SMOTE

# Load training dataset
X_train = joblib.load("dataset/X_train.pkl")
y_train = joblib.load("dataset/y_train.pkl")

print("Original Class Distribution:")
print(y_train.value_counts())

# Random Undersampling
rus = RandomUnderSampler(random_state=42)

X_under, y_under = rus.fit_resample(X_train, y_train)

print("\nAfter Random Undersampling:")
print(y_under.value_counts())

# Random Oversampling
ros = RandomOverSampler(sampling_strategy=0.1, random_state=42)

X_over, y_over = ros.fit_resample(X_train, y_train)

print("\nAfter Random Oversampling:")
print(y_over.value_counts())

# SMOTE
smote = SMOTE(sampling_strategy=0.1, random_state=42)

X_smote, y_smote = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(y_smote.value_counts())

# Visualize class distributions
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

y_train.value_counts().sort_index().plot(kind="bar", ax=axes[0], title="Original")

y_under.value_counts().sort_index().plot(kind="bar", ax=axes[1], title="Undersampling")

y_over.value_counts().sort_index().plot(kind="bar", ax=axes[2], title="Oversampling")

y_smote.value_counts().sort_index().plot(kind="bar", ax=axes[3], title="SMOTE")

plt.tight_layout()
plt.show()

# Save SMOTE dataset
joblib.dump(X_smote, "dataset/X_train_smote.pkl")
joblib.dump(y_smote, "dataset/y_train_smote.pkl")

print("\nSMOTE Dataset Saved Successfully!")