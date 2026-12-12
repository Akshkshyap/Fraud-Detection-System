import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

from src.predict import (
    predict_transactions,
    model_info,
    features
)

from src.database import (
    initialize_database,
    save_transactions,
    get_transaction_history,
    get_statistics,
    clear_history
)


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize SQLite database
initialize_database()


# Project directory
BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "creditcard.csv"

MODEL_PATH = BASE_DIR / "models"


# =====================================
# CUSTOM STYLING
# =====================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# SESSION STATE
# =====================================

if "results" not in st.session_state:
    st.session_state.results = None


# =====================================
# LOAD DEMO DATASET
# =====================================

@st.cache_data
def load_demo_data():

    df = pd.read_csv(DATASET_PATH)

    legitimate = df[df["Class"] == 0].sample(
        n=950,
        random_state=42
    )

    fraud = df[df["Class"] == 1].sample(
        n=50,
        random_state=42
    )

    sample = pd.concat(
        [legitimate, fraud],
        ignore_index=True
    )

    sample = sample.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    return sample


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("🛡️ FraudGuard AI")

st.sidebar.caption(
    "Intelligent Financial Fraud Detection"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Transaction Analysis",
        "Transaction History",
        "Model Performance",
        "About"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Active Model")

st.sidebar.success(
    model_info["model_name"]
)

st.sidebar.metric(
    "Model F1 Score",
    f'{model_info["f1_score"]:.4f}'
)

st.sidebar.caption(
    "Machine Learning Powered Analytics"
)


# =====================================
# OVERVIEW PAGE
# =====================================

if page == "Overview":

    st.title("🛡️ FraudGuard AI")

    st.subheader(
        "Financial Transaction Fraud Detection System"
    )

    st.write(
        "Analyze financial transactions using machine "
        "learning and identify potentially fraudulent activity."
    )

    st.divider()

    results = st.session_state.results

    if results is None:

        st.info(
            "No transactions have been analyzed yet. "
            "Load the demo dataset or visit Transaction Analysis."
        )

        if st.button(
            "Load Demo Transactions",
            type="primary"
        ):

            try:

                with st.spinner("Analyzing transactions..."):

                    demo = load_demo_data()

                    results = predict_transactions(demo)

                    save_transactions(
                        results,
                        model_info["model_name"],
                        "Demo"
                    )

                    st.session_state.results = results

                st.rerun()

            except Exception as e:

                st.error(str(e))

    else:

        # Calculate transaction statistics
        total = len(results)

        fraud = int(
            (results["Prediction"] == 1).sum()
        )

        legitimate = total - fraud

        fraud_rate = (fraud / total) * 100

        fraud_amount = pd.to_numeric(
            results.loc[
                results["Prediction"] == 1,
                "Amount"
            ]
        ).sum()


        # Dashboard metrics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Transactions",
            f"{total:,}"
        )

        col2.metric(
            "Legitimate",
            f"{legitimate:,}"
        )

        col3.metric(
            "Flagged Transactions",
            f"{fraud:,}"
        )

        col4.metric(
            "Flagged Rate",
            f"{fraud_rate:.2f}%"
        )

        st.metric(
            "Total Flagged Amount",
            f"{fraud_amount:,.2f}"
        )

        st.caption(
            "These statistics represent the latest analysis."
        )

        st.divider()


        # Transaction distribution and risk charts
        col1, col2 = st.columns(2)

        with col1:

            distribution = pd.DataFrame({
                "Status": [
                    "Legitimate",
                    "Fraudulent"
                ],
                "Count": [
                    legitimate,
                    fraud
                ]
            })

            fig = px.pie(
                distribution,
                names="Status",
                values="Count",
                hole=0.5,
                title="Transaction Distribution",
                color="Status",
                color_discrete_map={
                    "Legitimate": "#22C55E",
                    "Fraudulent": "#EF4444"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


        with col2:

            fig = px.histogram(
                results,
                x="Fraud_Score",
                color="Status",
                nbins=30,
                title="Fraud Risk Distribution",
                color_discrete_map={
                    "Legitimate": "#22C55E",
                    "Fraudulent": "#EF4444"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


        # Transaction amount analysis
        st.subheader("Transaction Amount Analysis")

        chart_data = results.copy()

        chart_data["Amount"] = pd.to_numeric(
            chart_data["Amount"]
        )

        fig = px.scatter(
            chart_data,
            x="Amount",
            y="Fraud_Score",
            color="Status",
            title="Transaction Amount vs Fraud Risk",
            color_discrete_map={
                "Legitimate": "#22C55E",
                "Fraudulent": "#EF4444"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


        # Highest risk transactions
        st.subheader("Highest Risk Transactions")

        suspicious = results.sort_values(
            by="Fraud_Score",
            ascending=False
        ).head(10)

        st.dataframe(
            suspicious[
                ["Amount", "Fraud_Score", "Status"]
            ],
            use_container_width=True,
            hide_index=True
        )


# =====================================
# TRANSACTION ANALYSIS PAGE
# =====================================

elif page == "Transaction Analysis":

    st.title("🔍 Transaction Analysis")

    st.write(
        "Upload transaction data or use the demo "
        "dataset to detect potentially fraudulent activity."
    )

    input_type = st.radio(
        "Select Input Method",
        [
            "Upload CSV",
            "Use Demo Dataset"
        ],
        horizontal=True
    )

    data = None


    # CSV upload
    if input_type == "Upload CSV":

        uploaded_file = st.file_uploader(
            "Upload Transaction CSV",
            type=["csv"]
        )

        with st.expander("Required CSV Features"):

            st.write(", ".join(features))

            st.info(
                "Time and Amount must be unscaled. "
                "V1–V28 must use the same feature "
                "representation as the training dataset."
            )

            template = pd.DataFrame(
                columns=features
            )

            st.download_button(
                "Download CSV Template",
                template.to_csv(index=False),
                file_name="transaction_template.csv",
                mime="text/csv"
            )

        if uploaded_file is not None:

            try:

                data = pd.read_csv(uploaded_file)

            except Exception as e:

                st.error(f"Unable to read CSV: {e}")


    # Demo dataset
    else:

        st.info(
            "The demo contains 950 legitimate and "
            "50 fraudulent transactions. Its fraud rate "
            "is intentionally higher than the original dataset."
        )

        try:

            data = load_demo_data()

        except Exception as e:

            st.error(str(e))


    # Display input data
    if data is not None:

        st.subheader("Input Data Preview")

        st.dataframe(
            data.head(10),
            use_container_width=True
        )

        st.write(
            f"Total input transactions: {len(data):,}"
        )


        # Prediction button
        if st.button(
            "Analyze Transactions",
            type="primary"
        ):

            try:

                with st.spinner("Detecting fraud..."):

                    results = predict_transactions(data)

                    if input_type == "Upload CSV":

                        source = "Uploaded CSV"

                    else:

                        source = "Demo"


                    # Save predictions in SQLite
                    save_transactions(
                        results,
                        model_info["model_name"],
                        source
                    )

                    st.session_state.results = results

                st.success(
                    "Transaction analysis completed successfully!"
                )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


    # Display prediction results
    results = st.session_state.results

    if results is not None:

        st.divider()

        st.subheader("Latest Prediction Results")

        fraud_count = int(
            (results["Prediction"] == 1).sum()
        )

        legitimate_count = len(results) - fraud_count

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Analyzed",
            len(results)
        )

        col2.metric(
            "Legitimate",
            legitimate_count
        )

        col3.metric(
            "Flagged",
            fraud_count
        )


        # Filter results
        filter_option = st.selectbox(
            "Filter Transactions",
            [
                "All Transactions",
                "Fraudulent",
                "Legitimate"
            ]
        )

        filtered = results.copy()

        if filter_option != "All Transactions":

            filtered = filtered[
                filtered["Status"] == filter_option
            ]

        filtered = filtered.sort_values(
            by="Fraud_Score",
            ascending=False
        )


        # Display selected columns
        display_columns = [
            "Time",
            "Amount",
            "Fraud_Score",
            "Prediction",
            "Status"
        ]

        if "Class" in filtered.columns:

            display_columns.append("Class")


        st.dataframe(
            filtered[display_columns],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Fraud_Score":
                    st.column_config.ProgressColumn(
                        "Fraud Risk Score",
                        min_value=0,
                        max_value=1,
                        format="%.3f"
                    )
            }
        )


        # Download prediction results
        st.download_button(
            label="Download Prediction Results",
            data=filtered.to_csv(index=False),
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )


        # Clear current session results
        if st.button("Clear Results"):

            st.session_state.results = None

            st.rerun()


# =====================================
# TRANSACTION HISTORY PAGE
# =====================================

elif page == "Transaction History":

    st.title("🗃️ Transaction History")

    st.write(
        "View and analyze previously processed transactions."
    )

    stats = get_statistics()

    history = get_transaction_history()


    # Historical metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f'{stats["total"]:,}'
    )

    col2.metric(
        "Analysis Batches",
        f'{stats["batches"]:,}'
    )

    col3.metric(
        "Legitimate",
        f'{stats["legitimate"]:,}'
    )

    col4.metric(
        "Flagged Transactions",
        f'{stats["fraud"]:,}'
    )

    st.metric(
        "Total Flagged Amount",
        f'{stats["fraud_amount"]:,.2f}'
    )

    st.caption(
        "Historical statistics include repeated analyses "
        "and demo transactions."
    )

    st.divider()


    if history.empty:

        st.info("No transaction history available.")

    else:

        # Historical transaction distribution
        distribution = pd.DataFrame({
            "Status": [
                "Legitimate",
                "Fraudulent"
            ],
            "Count": [
                stats["legitimate"],
                stats["fraud"]
            ]
        })

        fig = px.pie(
            distribution,
            names="Status",
            values="Count",
            hole=0.5,
            title="Historical Transaction Distribution",
            color="Status",
            color_discrete_map={
                "Legitimate": "#22C55E",
                "Fraudulent": "#EF4444"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


        # Filter transaction history
        st.subheader("Filter Transaction History")

        col1, col2 = st.columns(2)

        with col1:

            status_filter = st.selectbox(
                "Transaction Status",
                [
                    "All",
                    "Fraudulent",
                    "Legitimate"
                ]
            )

        with col2:

            source_filter = st.selectbox(
                "Transaction Source",
                [
                    "All",
                    "Demo",
                    "Uploaded CSV"
                ]
            )


        filtered = history.copy()

        if status_filter != "All":

            filtered = filtered[
                filtered["status"] == status_filter
            ]

        if source_filter != "All":

            filtered = filtered[
                filtered["source"] == source_filter
            ]


        # Filter by batch ID
        batch_options = [
            "All"
        ] + history["batch_id"].unique().tolist()

        selected_batch = st.selectbox(
            "Analysis Batch",
            batch_options
        )

        if selected_batch != "All":

            filtered = filtered[
                filtered["batch_id"] == selected_batch
            ]


        # Display stored transactions
        st.subheader("Stored Transactions")

        st.write(
            f"Showing {len(filtered):,} records"
        )

        st.dataframe(
            filtered[
                [
                    "id",
                    "amount",
                    "fraud_score",
                    "status",
                    "model_name",
                    "source",
                    "created_at"
                ]
            ],
            use_container_width=True,
            hide_index=True,
            column_config={
                "fraud_score":
                    st.column_config.ProgressColumn(
                        "Fraud Risk Score",
                        min_value=0,
                        max_value=1,
                        format="%.3f"
                    ),

                "created_at": "Analyzed At (UTC)"
            }
        )


        # Download historical records
        st.download_button(
            "Download Transaction History",
            data=filtered.to_csv(index=False),
            file_name="transaction_history.csv",
            mime="text/csv"
        )


        # Manage database
        st.divider()

        with st.expander("Manage Database"):

            st.warning(
                "Deleting history will permanently "
                "remove all stored transaction records."
            )

            confirm = st.checkbox(
                "I confirm that I want to delete all history."
            )

            if st.button(
                "Delete All History",
                disabled=not confirm
            ):

                clear_history()

                st.session_state.results = None

                st.rerun()


# =====================================
# MODEL PERFORMANCE PAGE
# =====================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.subheader("Selected Machine Learning Model")

    st.success(
        model_info["model_name"]
    )


    # Selected model metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f'{model_info["accuracy"] * 100:.2f}%'
    )

    col2.metric(
        "Precision",
        f'{model_info["precision"] * 100:.2f}%'
    )

    col3.metric(
        "Recall",
        f'{model_info["recall"] * 100:.2f}%'
    )

    col4.metric(
        "F1 Score",
        f'{model_info["f1_score"]:.4f}'
    )

    st.metric(
        "Average Precision",
        f'{model_info["average_precision"]:.4f}'
    )

    st.caption(
        "Evaluation: Exploratory test-set comparison. "
        "These metrics are not independently validated "
        "production performance estimates."
    )

    st.divider()


    # Model comparison
    st.subheader("Machine Learning Model Comparison")

    comparison = pd.read_csv(
        MODEL_PATH / "model_comparison.csv"
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )


    # Select comparison metric
    metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "F1 Score",
            "Precision",
            "Recall",
            "Accuracy",
            "Average Precision"
        ]
    )

    comparison = comparison.sort_values(
        by=metric,
        ascending=True
    )

    fig = px.bar(
        comparison,
        x=metric,
        y="Model",
        orientation="h",
        color=metric,
        color_continuous_scale="Blues",
        title=f"Model Comparison - {metric}"
    )

    fig.update_xaxes(range=[0, 1])

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # Feature importance
    st.divider()

    st.subheader("Random Forest Feature Importance")

    importance_path = (
        MODEL_PATH / "feature_importance.csv"
    )

    if importance_path.exists():

        importance = pd.read_csv(
            importance_path
        ).head(10)

        fig = px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Teal"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Feature importance is calculated from "
            "the baseline Random Forest model."
        )


# =====================================
# ABOUT PAGE
# =====================================

elif page == "About":

    st.title("ℹ️ About FraudGuard AI")

    st.markdown("""
    ## Project Overview

    FraudGuard AI is a machine learning-based financial
    transaction fraud detection system designed to identify
    suspicious transactions in highly imbalanced datasets.

    ## Key Features

    - Interactive fraud detection dashboard
    - Batch transaction prediction
    - CSV upload and export
    - Fraud risk score visualization
    - Persistent transaction history
    - Historical transaction filtering
    - Machine learning model comparison

    ## Machine Learning Algorithms

    - Logistic Regression
    - Decision Tree
    - Random Forest

    ## Class Imbalance Techniques

    - Random Undersampling
    - Random Oversampling
    - SMOTE
    - Class Weighting

    ## Evaluation Metrics

    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - ROC-AUC
    - Average Precision

    ## Technology Stack

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Imbalanced-learn
    - Joblib
    - Streamlit
    - Plotly
    - SQLite

    ## Dataset

    Credit Card Fraud Detection Dataset containing
    anonymized financial transaction features.

    ## Database

    SQLite is used to permanently store transaction
    predictions, risk scores, analysis batches,
    transaction sources and analysis timestamps.

    ## Limitations

    This application is an educational machine learning
    prototype. It requires transaction features compatible
    with the original training dataset.

    Fraud risk scores are model-generated estimates and
    should not be treated as confirmed fraud probabilities.

    The demo dataset may include training samples.

    The application is intended for local, single-user use
    and should not automatically approve or block real
    financial transactions.
    """)

    st.divider()

    st.markdown(
        "**Developed by Aksh**"
    )