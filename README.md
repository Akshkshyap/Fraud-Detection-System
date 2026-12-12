<<<<<<< HEAD
# 🛡️ FraudGuard AI

### Machine Learning-Based Financial Transaction Fraud Detection System

FraudGuard AI is an end-to-end machine learning application designed to identify potentially fraudulent financial transactions using classification algorithms, class imbalance handling techniques and interactive risk analytics.

The system integrates a machine learning prediction engine, a Streamlit dashboard and an SQLite database for persistent transaction history.

## Features

- Financial transaction fraud detection using machine learning.
- Comparison of eight model configurations.
- Class imbalance handling using SMOTE and class weighting.
- Automated model selection based on F1-score.
- Batch transaction prediction through CSV uploads.
- Interactive fraud risk visualization.
- Persistent transaction history using SQLite.
- Historical transaction filtering and batch tracking.
- Model performance comparison and feature importance analysis.
- Downloadable prediction results.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Class Imbalance | Imbalanced-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Frontend | Streamlit |
| Database | SQLite |
| Model Serialization | Joblib |

## Dataset

The project uses the Credit Card Fraud Detection dataset containing 284,807 financial transactions, of which 492 are labeled fraudulent.

The dataset contains 30 input features, including 28 anonymized PCA-transformed features, transaction time and transaction amount.

Dataset: Kaggle — Credit Card Fraud Detection by Machine Learning Group, ULB.

## Machine Learning Models

The following model configurations were implemented and compared:

1. Logistic Regression
2. Weighted Logistic Regression
3. SMOTE Logistic Regression
4. Decision Tree
5. Weighted Decision Tree
6. Random Forest
7. Weighted Random Forest
8. SMOTE Random Forest

## Handling Class Imbalance

The original dataset is highly imbalanced. The following techniques were explored:

- Random Undersampling
- Random Oversampling
- Synthetic Minority Oversampling Technique (SMOTE)
- Class Weighting

Resampling was applied only to training data to avoid contaminating the testing dataset.

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- Average Precision
- Precision-Recall Curve

The application automatically selects the model with the highest F1-score from the exploratory model comparison.

## System Architecture

```text
Transaction Dataset
        |
Data Preprocessing
        |
Class Imbalance Handling
        |
Machine Learning Training
        |
Model Evaluation and Selection
        |
Saved Prediction Model
        |
Streamlit Application
        |
Transaction Prediction
        |
Dashboard + SQLite Database
```

## Application Screenshots

### Overview Dashboard

![Dashboard](screenshots/dashboard.png)

### Transaction Analysis

![Transaction Analysis](screenshots/analysis.png)

### Transaction History

![Transaction History](screenshots/history.png)

### Model Performance

![Model Performance](screenshots/performance.png)

### Model Comparison

![Model Comparison](screenshots/comparison.png)

## Project Structure

```text
Fraud-Detection-System/
├── .streamlit/
│   └── config.toml
├── dataset/
├── models/
├── screenshots/
├── src/
│   ├── analysis.py
│   ├── preprocessing.py
│   ├── imbalance.py
│   ├── train.py
│   ├── train_trees.py
│   ├── evaluate.py
│   ├── select_model.py
│   ├── predict.py
│   └── database.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/Akshkshyap/Fraud-Detection-System.git
cd Fraud-Detection-System
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the required directories:

```bash
mkdir -p dataset models
```

Download the Credit Card Fraud Detection dataset from Kaggle and place `creditcard.csv` inside the `dataset/` directory.

## Train the Models

Execute the following scripts in order:

```bash
python src/preprocessing.py
python src/imbalance.py
python src/train.py
python src/train_trees.py
python src/evaluate.py
python src/select_model.py
```

Close the visualization windows as they appear to allow the scripts to continue.

Initialize the database:

```bash
python src/database.py
```

## Run the Application

```bash
streamlit run app.py
```

Open the local Streamlit application in your browser at port 8501.

## Limitations

- The application requires transaction features compatible with the original dataset.
- Fraud risk scores are model-generated estimates rather than calibrated probabilities.
- Model selection uses an exploratory test-set comparison, not an independent final holdout.
- Demo transactions may include training samples.
- The application is intended for local, single-user educational use rather than production financial decision-making.

## Future Improvements

- Independent validation using unseen transaction data.
- Fraud score calibration and threshold optimization.
- REST API integration.
- Real-time transaction processing.
- Model drift monitoring.
- Secure multi-user deployment.

## Author

**Aksh**
=======
# Fraud-Detection-System
>>>>>>> 033df2b261233ffd6f9c85e3650e2fb6193760a0
