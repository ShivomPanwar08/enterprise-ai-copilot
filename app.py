import os
import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

load_dotenv()

from setup_db import (
    build_database_and_model,
    ingest_uploaded_file,
    get_schema_summary,
)

# Ensure IBM Telco DB and Scikit-Learn model exist on cold start
if not os.path.exists("data/enterprise.db") or not os.path.exists(
    "data/churn_model.joblib"
):
    with st.spinner("Initializing IBM Telco SQLite database & training ML model..."):
        build_database_and_model()

from agent.graph import build_copilot_graph

st.set_page_config(page_title="Enterprise Self-Healing Data Copilot", layout="wide")

st.title("Enterprise Self-Healing Data Copilot")
st.caption(
    "LangGraph Autonomous Agent • Self-Healing SQLite Engine • Scikit-Learn Churn Inference • LangSmith Traced"
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "graph" not in st.session_state:
    st.session_state.graph = build_copilot_graph()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("System Telemetry")
    st.markdown(f"**Session Thread:** `{st.session_state.thread_id[:8]}...`")
    langsmith_active = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    st.markdown(
        f"**LangSmith Observability:** {'🟢 Active' if langsmith_active else '⚪ Disabled'}"
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.button("Reset Telco DB", use_container_width=True):
            with st.spinner("Restoring IBM Telco dataset..."):
                build_database_and_model()
                st.session_state.pop("last_uploaded", None)
                st.session_state.thread_id = str(uuid.uuid4())
                st.session_state.chat_history = []
            st.rerun()

    st.divider()
    st.subheader("Active Database Schema")
    for tbl in get_schema_summary():
        with st.expander(f"`{tbl['table']}` ({tbl['rows']:,} rows)"):
            st.code(", ".join(tbl["columns"]), language="text")

    st.divider()
    st.subheader("Optional Custom Dataset")
    uploaded_file = st.file_uploader(
        "Upload CSV, Excel, or SQLite DB",
        type=["csv", "xlsx", "db", "sqlite"],
        help="Replaces the active SQLite database to test dynamic schema inspection on custom files.",
    )
    if uploaded_file is not None:
        if st.session_state.get("last_uploaded") != uploaded_file.name:
            with st.spinner(f"Ingesting {uploaded_file.name}..."):
                ingest_uploaded_file(uploaded_file, filename=uploaded_file.name)
                st.session_state.last_uploaded = uploaded_file.name
                st.session_state.thread_id = str(uuid.uuid4())
                st.session_state.chat_history = []
            st.success(f"Loaded `{uploaded_file.name}`!")
            st.rerun()

    st.divider()
    st.subheader("IBM Telco Sample Prompts")
    st.markdown(
        """
    - *Find the top 5 Month-to-month Fiber optic customers with the highest monthly charges and predict their churn risk.*
    - *Compare actual churn rates across different contract types and payment methods.*
    - *Identify senior citizens with tenure under 6 months who lack tech support, and score their churn probability.*
    """
    )

def extract_clean_text(content) -> str:
    """Extracts clean Markdown text from Gemini's list-based content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)

# Render chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("traces"):
            with st.expander("Agent Execution Trajectory & Self-Healing Logs"):
                for step in msg["traces"]:
                    st.markdown(step)

prompt = st.chat_input(
    "Ask a question about customers, services, billing, or churn predictions..."
)

if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        traces = []
        final_answer = ""
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        with st.status("Executing multi-agent workflow...", expanded=True) as status:
            for event in st.session_state.graph.stream(
                {"messages": [HumanMessage(content=prompt)], "sql_error_count": 0},
                config=config,
                stream_mode="updates",
            ):
                for node_name, node_output in event.items():
                    if node_name == "reasoner":
                        ai_msg: AIMessage = node_output["messages"][-1]
                        if ai_msg.tool_calls:
                            for tc in ai_msg.tool_calls:
                                log = f"🧠 **Agent Tool Call:** `{tc['name']}` with args `{tc['args']}`"
                                st.write(log)
                                traces.append(log)
                        elif ai_msg.content:
                            final_answer = extract_clean_text(ai_msg.content)

                    elif node_name == "tools":
                        tool_msg: ToolMessage = node_output["messages"][-1]
                        content_str = str(tool_msg.content)
                        if "SQL_EXECUTION_ERROR" in content_str:
                            log = f"🩹 **Self-Healing Triggered:** Intercepted SQL error and routed back to agent.\n```text\n{content_str}\n```"
                            st.warning("Intercepted SQL error — self-healing in progress...")
                        else:
                            log = f"🛠️ **Tool Output (`{tool_msg.name}`):**\n```text\n{content_str[:650]}\n```"
                        traces.append(log)

            status.update(label="Execution complete", state="complete", expanded=False)

        st.markdown(final_answer)
        if traces:
            with st.expander("Agent Execution Trajectory & Self-Healing Logs"):
                for step in traces:
                    st.markdown(step)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": final_answer, "traces": traces}
        )