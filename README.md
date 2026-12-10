# Enterprise Self-Healing Data & ML Copilot

An autonomous, fault-tolerant Text-to-SQL and Machine Learning analytics agent built with **LangGraph**, **Google Gemini**, **Scikit-Learn**, **SQLite**, **LangSmith**, and **Docker**.

When an LLM hallucinates column names or table joins, traditional Text-to-SQL pipelines crash or expose raw database tracebacks. This copilot catches `sqlite3.Error` exceptions at runtime, inspects live database DDL, self-corrects its SQL query (up to 3 retries), runs real-time customer churn inference, and presents plain-English business insights through a Streamlit interface.

---

## Architecture & Agentic Workflow

```text
User Prompt (Streamlit UI)
       │
       ▼
┌──────────────┐     Tool Calls      ┌─────────────────────────────────┐
│   Reasoner   │ ──────────────────► │  1. inspect_schema              │
│   (Gemini)   │                     │  2. execute_sql (Read-Only)     │
└──────▲───────┘                     │  3. predict_customer_churn (ML) │
       │                             └────────────────┬────────────────┘
       │                                              │
       │  SQL_EXECUTION_ERROR                         ▼
       │  (sql_error_count <= 3)           ┌─────────────────────┐
       └────────────────────────────────── │  post_tool_monitor  │
                                           └──────────┬──────────┘
                                                      │ Success / Max Retries
                                                      ▼
                                         Executive Summary + Trajectory Log
```

### Key Features
* **Runtime SQL Self-Healing:** Intercepts SQL syntax and schema errors as structured tool diagnostics, inspects the normalized 3-table schema (`customers`, `services`, `billing`), and rewrites broken queries silently before responding.
* **Normalized Relational Database:** Normalizes the IBM Telco Customer Churn dataset (7,043 records) across three linked SQLite tables (`customer_id` foreign key) to test multi-table `JOIN` reasoning.
* **Integrated Scikit-Learn Inference:** Combines SQL querying with a serialized `RandomForestClassifier` pipeline (`StandardScaler` + `OneHotEncoder`, balanced class weights) to score live customer churn probabilities and risk tiers (`High`, `Medium`, `Low`).
* **SQL Guardrails & Context Management:** Enforces strict read-only query validation (`SELECT` / `WITH` only), parameterized SQL queries for ML inference, and 25-row result truncation to prevent token overflow.
* **Thread Persistence & Observability:** Uses LangGraph `SqliteSaver` for multi-turn conversation memory and **LangSmith** (`LANGCHAIN_TRACING_V2`) for hierarchical span tracing, latency monitoring, and automated trajectory evaluation.

---

## Repository Structure

```text
self_healing_copilot/
├── agent/
│   ├── __init__.py
│   ├── graph.py            # LangGraph cyclic state machine, SqliteSaver, & Gemini reasoner
│   └── tools.py            # inspect_schema, read-only execute_sql, & predict_customer_churn
├── data/                   # Auto-generated SQLite DB (enterprise.db) & churn_model.joblib
├── app.py                  # Streamlit UI, live schema explorer, & agent trajectory viewer
├── setup_db.py             # Dataset ingestion, 3-table normalization, & ML pipeline training
├── eval_langsmith.py       # Automated trajectory & self-healing evaluation script
├── Dockerfile              # Production container build with pre-seeded DB & ML artifact
├── .dockerignore
├── .gitignore
└── requirements.txt
```

---

## Quickstart (Local Setup)

### 1. Clone & Create Virtual Environment
```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory:
```env
GOOGLE_API_KEY=your_gemini_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=self-healing-data-copilot
```

### 3. Seed Database & Launch Streamlit
```bash
python setup_db.py
streamlit run app.py
```

---

## Docker Deployment

The `Dockerfile` pre-builds the SQLite database and trains the Scikit-Learn pipeline during image creation for fast container startup.

```bash
# Build the Docker image
docker build -t data-copilot .

# Run the container (injecting .env secrets at runtime)
docker run -d -p 8501:8501 --env-file .env --name copilot-app data-copilot
```
Open `http://localhost:8501` in your browser.

---

## Example Prompts
* *"Show me the full account profile and churn risk for customer ID 3679-XASPY."*
* *"Which contract type has the highest average monthly bill among fiber optic internet users?"*
* *"Identify the top 5 highest-paying month-to-month customers and predict their churn risk."*

---

## Tech Stack
* **Agent Orchestration & Memory:** LangGraph, LangChain, SqliteSaver
* **LLM & Observability:** Google Gemini (`ChatGoogleGenerativeAI`), LangSmith
* **Data & Machine Learning:** SQLite, Pandas, Scikit-Learn (`ColumnTransformer`, `RandomForestClassifier`), Joblib
* **Frontend & Containerization:** Streamlit, Docker