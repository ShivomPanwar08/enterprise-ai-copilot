import sqlite3
import joblib
import pandas as pd
from langchain_core.tools import tool

DB_PATH = "data/enterprise.db"
MODEL_PATH = "data/churn_model.joblib"


@tool
def inspect_schema() -> str:
    """
    Inspects the live SQLite database schema, returning all table names,
    column names, data types, and sample values. Always call this before writing SQL
    if you have not seen the exact schema in the current conversation.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]

        if not tables:
            conn.close()
            return "Database is empty (0 tables found)."

        schema_report = []
        for table in tables:
            cursor.execute(f"PRAGMA table_info({table});")
            cols = cursor.fetchall()
            col_defs = ", ".join([f"{c[1]} ({c[2]})" for c in cols])
            schema_report.append(f"Table `{table}`: {col_defs}")

        conn.close()
        return "\n".join(schema_report)
    except Exception as e:
        return f"Schema Inspection Error: {str(e)}"


@tool
def execute_sql(query: str) -> str:
    """
    Executes a read-only SQL SELECT query against the enterprise SQLite database.
    If a syntax error or missing column/table occurs, returns the exact database error
    so you can self-correct the SQL query and retry.
    """
    normalized = query.strip().upper()
    if not normalized.startswith("SELECT") and not normalized.startswith("WITH"):
        return "SECURITY_ERROR: Only read-only SELECT or WITH queries are permitted."

    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query(query, conn)
        conn.close()

        if df.empty:
            return "Query executed successfully, but returned 0 rows."

        total_rows = len(df)
        preview = df.head(25).to_markdown(index=False)
        return f"Returned {total_rows} rows (showing up to 25):\n\n{preview}"

    except Exception as e:
        return (
            f"SQL_EXECUTION_ERROR: {str(e)}\n"
            f"ACTION_REQUIRED: Call `inspect_schema` to verify exact table and column names, "
            f"fix the SQL syntax or schema hallucination, and call `execute_sql` again."
        )


@tool
def predict_customer_churn(customer_ids: list[str]) -> str:
    """
    Runs the Scikit-Learn churn prediction inference pipeline for a list of IBM Telco
    customer IDs (e.g., ['7590-VHVEG', '5575-GNVDE']). Joins customer demographics,
    subscribed services, and billing records from SQLite and returns churn probabilities.
    """
    if not customer_ids:
        return "Please provide at least one valid customer_id."

    try:
        artifact = joblib.load(MODEL_PATH)
        model = artifact["pipeline"]
        features = artifact["features"]

        conn = sqlite3.connect(DB_PATH)
        placeholders = ",".join(["?"] * len(customer_ids))
        query = f"""
            SELECT c.customer_id, c.gender, c.senior_citizen, c.partner, c.dependents, c.tenure,
                   s.phone_service, s.multiple_lines, s.internet_service, s.online_security,
                   s.online_backup, s.device_protection, s.tech_support, s.streaming_tv, s.streaming_movies,
                   b.contract, b.paperless_billing, b.payment_method, b.monthly_charges, b.total_charges
            FROM customers c
            JOIN services s ON c.customer_id = s.customer_id
            JOIN billing b ON c.customer_id = b.customer_id
            WHERE c.customer_id IN ({placeholders})
        """
        df = pd.read_sql_query(query, conn, params=customer_ids)
        conn.close()

        if df.empty:
            return f"No matching records found for customer_ids: {customer_ids}"

        probs = model.predict_proba(df[features])[:, 1]
        df["churn_probability_%"] = (probs * 100).round(2)
        df["risk_tier"] = pd.cut(
            probs,
            bins=[-0.01, 0.35, 0.65, 1.01],
            labels=["Low Risk", "Medium Risk", "High Risk"],
        )

        cols = [
            "customer_id",
            "contract",
            "internet_service",
            "monthly_charges",
            "churn_probability_%",
            "risk_tier",
        ]
        return df[cols].to_markdown(index=False)

    except Exception as e:
        return f"ML_INFERENCE_ERROR: {str(e)}"