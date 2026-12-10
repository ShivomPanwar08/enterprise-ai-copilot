import sqlite3
from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agent.tools import inspect_schema, execute_sql, predict_customer_churn

MAX_SELF_HEAL_RETRIES = 3


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    sql_error_count: int


SYSTEM_PROMPT = """You are an Enterprise Customer Insights & Retention Copilot designed for business leaders and non-technical stakeholders.

OPERATING RULES:
1. Always call `inspect_schema` first on a new question unless you already know the exact structure.
2. Notice the default dataset spans three linked tables (`customers`, `services`, `billing`) via `customer_id`.
3. If `execute_sql` returns `SQL_EXECUTION_ERROR`, inspect the schema, fix the query, and retry silently (up to 3 times) without mentioning errors to the user.
4. When asked about churn risk, query the relevant `customer_id` values first and score them via `predict_customer_churn`.
5. COMMUNICATION STYLE (CRITICAL):
   - Write in clear, plain business English for non-technical executives. Never mention SQL, database tables, schemas, joins, or technical error terms.
   - Start with a 1-2 sentence plain-English takeaway (e.g., who the customer is and their overall risk level).
   - Group details into clean, readable Markdown tables or bullet points with human-friendly labels (e.g., "Monthly Bill" instead of `monthly_charges`, "Tenure" instead of `tenure`).
   - End with 1-2 actionable business recommendations (e.g., retention offers or plan upgrades)."""

def build_copilot_graph():
    tools = [inspect_schema, execute_sql, predict_customer_churn]

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.0,
    ).bind_tools(tools)

    def reasoner_node(state: AgentState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    def post_tool_monitor(state: AgentState):
        """Tracks SQL self-healing retries across tool calls."""
        last_msg = state["messages"][-1]
        error_count = state.get("sql_error_count", 0)

        if isinstance(last_msg, ToolMessage) and "SQL_EXECUTION_ERROR" in str(
            last_msg.content
        ):
            error_count += 1
        elif isinstance(last_msg, ToolMessage) and "Returned " in str(last_msg.content):
            error_count = 0

        return {"sql_error_count": error_count}

    def route_after_reasoner(state: AgentState) -> Literal["tools", "__end__"]:
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "tools"
        return "__end__"

    def route_after_monitor(state: AgentState) -> Literal["reasoner", "__end__"]:
        if state.get("sql_error_count", 0) > MAX_SELF_HEAL_RETRIES:
            return "__end__"
        return "reasoner"

    workflow = StateGraph(AgentState)
    workflow.add_node("reasoner", reasoner_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("monitor", post_tool_monitor)

    workflow.add_edge(START, "reasoner")
    workflow.add_conditional_edges(
        "reasoner", route_after_reasoner, {"tools": "tools", "__end__": END}
    )
    workflow.add_edge("tools", "monitor")
    workflow.add_conditional_edges(
        "monitor", route_after_monitor, {"reasoner": "reasoner", "__end__": END}
    )

    conn = sqlite3.connect("data/checkpoints.db", check_same_thread=False)
    memory = SqliteSaver(conn)

    return workflow.compile(checkpointer=memory)