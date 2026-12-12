import sqlite3
import pandas as pd
import uuid

from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing


# Database path
BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "fraud_history.db"


# Database connection
def get_connection():

    conn = sqlite3.connect(DB_PATH)

    return conn


# Create database table
def initialize_database():

    with closing(get_connection()) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                transaction_time REAL,
                amount REAL NOT NULL,
                fraud_score REAL NOT NULL,
                prediction INTEGER NOT NULL,
                status TEXT NOT NULL,
                model_name TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        conn.commit()


# Save prediction results
def save_transactions(results, model_name, source):

    batch_id = str(uuid.uuid4())

    timestamp = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    records = []

    for _, row in results.iterrows():

        records.append((
            batch_id,
            float(row["Time"]),
            float(row["Amount"]),
            float(row["Fraud_Score"]),
            int(row["Prediction"]),
            row["Status"],
            model_name,
            source,
            timestamp
        ))

    with closing(get_connection()) as conn:

        cursor = conn.cursor()

        cursor.executemany("""
            INSERT INTO transactions (
                batch_id,
                transaction_time,
                amount,
                fraud_score,
                prediction,
                status,
                model_name,
                source,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, records)

        conn.commit()

    return batch_id


# Retrieve transaction history
def get_transaction_history():

    with closing(get_connection()) as conn:

        query = """
            SELECT *
            FROM transactions
            ORDER BY id DESC
        """

        history = pd.read_sql_query(query, conn)

    return history


# Historical statistics
def get_statistics():

    with closing(get_connection()) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT batch_id),

                COALESCE(SUM(
                    CASE WHEN prediction = 1
                    THEN 1 ELSE 0 END
                ), 0),

                COALESCE(SUM(
                    CASE WHEN prediction = 0
                    THEN 1 ELSE 0 END
                ), 0),

                COALESCE(SUM(
                    CASE WHEN prediction = 1
                    THEN amount ELSE 0 END
                ), 0)

            FROM transactions
        """)

        result = cursor.fetchone()

    return {
        "total": result[0],
        "batches": result[1],
        "fraud": result[2],
        "legitimate": result[3],
        "fraud_amount": result[4]
    }


# Delete all transaction history
def clear_history():

    with closing(get_connection()) as conn:

        cursor = conn.cursor()

        cursor.execute("DELETE FROM transactions")

        conn.commit()


# Test database
if __name__ == "__main__":

    initialize_database()

    print("Database initialized successfully!")

    print("Database Location:", DB_PATH)

    print("\nDatabase Statistics:")

    print(get_statistics())