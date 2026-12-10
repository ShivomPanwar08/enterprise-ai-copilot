import os
import re
import sqlite3
import urllib.request
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

os.makedirs("data", exist_ok=True)
DB_PATH = "data/enterprise.db"
MODEL_PATH = "data/churn_model.joblib"
RAW_CSV_PATH = "data/Telco-Customer-Churn.csv"

IBM_TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert CamelCase and spaces into clean snake_case for SQLite."""
    df.columns = [
        re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(col)).strip().lower()
        for col in df.columns
    ]
    df.columns = [re.sub(r"\W+", "_", c).strip("_") for c in df.columns]
    return df


def build_database_and_model():
    """Downloads IBM Telco CSV, normalizes into 3 SQLite tables, and trains ML model."""
    if not os.path.exists(RAW_CSV_PATH):
        print("Downloading IBM Telco Customer Churn dataset...")
        urllib.request.urlretrieve(IBM_TELCO_URL, RAW_CSV_PATH)

    df = pd.read_csv(RAW_CSV_PATH)
    df = sanitize_columns(df)

    # Coerce 11 blank spaces in total_charges (where tenure == 0) to monthly_charges
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    df["total_charges"] = df["total_charges"].fillna(df["monthly_charges"])
    df["churned"] = (df["churn"].str.strip().str.lower() == "yes").astype(int)

    # Normalize into 3 relational tables for multi-table JOIN queries
    conn = sqlite3.connect(DB_PATH)

    customers_df = df[
        ["customer_id", "gender", "senior_citizen", "partner", "dependents", "tenure"]
    ]
    services_df = df[
        [
            "customer_id",
            "phone_service",
            "multiple_lines",
            "internet_service",
            "online_security",
            "online_backup",
            "device_protection",
            "tech_support",
            "streaming_tv",
            "streaming_movies",
        ]
    ]
    billing_df = df[
        [
            "customer_id",
            "contract",
            "paperless_billing",
            "payment_method",
            "monthly_charges",
            "total_charges",
            "churned",
        ]
    ]

    customers_df.to_sql("customers", conn, if_exists="replace", index=False)
    services_df.to_sql("services", conn, if_exists="replace", index=False)
    billing_df.to_sql("billing", conn, if_exists="replace", index=False)
    conn.close()
    print(f"[OK] Normalized 7,043 IBM Telco records into 3 SQLite tables at {DB_PATH}")

    # Train Scikit-Learn Churn Prediction Pipeline
    feature_cols = [
        "gender",
        "senior_citizen",
        "partner",
        "dependents",
        "tenure",
        "phone_service",
        "multiple_lines",
        "internet_service",
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
        "contract",
        "paperless_billing",
        "payment_method",
        "monthly_charges",
        "total_charges",
    ]

    X = df[feature_cols]
    y = df["churned"]

    numeric_cols = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)

    joblib.dump({"pipeline": clf, "features": feature_cols}, MODEL_PATH)
    print(f"[OK] Trained IBM Telco Churn model (Test Accuracy: {acc:.2%}) -> {MODEL_PATH}")


def ingest_uploaded_file(file_obj, filename: str) -> dict:
    """Optional runtime override: loads a custom CSV, Excel, or SQLite DB."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in [".db", ".sqlite", ".sqlite3"]:
        with open(DB_PATH, "wb") as f:
            f.write(file_obj.read())
        return {"status": "loaded_db"}

    df = pd.read_csv(file_obj) if ext == ".csv" else pd.read_excel(file_obj)
    df = sanitize_columns(df)
    table_name = (
        re.sub(r"\W+", "_", os.path.splitext(filename)[0].lower()).strip("_")
        or "uploaded_data"
    )

    conn = sqlite3.connect(DB_PATH)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    conn.close()
    return {"status": "ingested_tabular", "table": table_name, "rows": len(df)}


def get_schema_summary() -> list[dict]:
    """Returns active SQLite table names, row counts, and column lists for the UI."""
    if not os.path.exists(DB_PATH):
        return []
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    summary = []
    for t in tables:
        cursor.execute(f"SELECT COUNT(*) FROM {t};")
        row_count = cursor.fetchone()[0]
        cursor.execute(f"PRAGMA table_info({t});")
        cols = [c[1] for c in cursor.fetchall()]
        summary.append({"table": t, "rows": row_count, "columns": cols})
    conn.close()
    return summary


if __name__ == "__main__":
    build_database_and_model()