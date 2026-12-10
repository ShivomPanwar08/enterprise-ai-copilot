from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from agent.graph import build_copilot_graph

load_dotenv()
graph = build_copilot_graph()


def evaluate_trajectory(prompt: str) -> list[str]:
    called_tools = []
    config = {"configurable": {"thread_id": "langsmith-trajectory-eval"}}
    for event in graph.stream(
        {"messages": [HumanMessage(content=prompt)], "sql_error_count": 0},
        config=config,
    ):
        if "reasoner" in event:
            msg = event["reasoner"]["messages"][-1]
            if getattr(msg, "tool_calls", None):
                called_tools.extend([tc["name"] for tc in msg.tool_calls])
    return called_tools


if __name__ == "__main__":
    test_prompt = (
        "Find the top 3 Month-to-month Fiber optic customers by monthly_charges "
        "and predict their churn risk."
    )
    trajectory = evaluate_trajectory(test_prompt)
    print("Tool Call Trajectory:", trajectory)

    assert "inspect_schema" in trajectory, "Expected schema inspection first"
    assert "execute_sql" in trajectory, "Expected SQL JOIN execution"
    assert "predict_customer_churn" in trajectory, "Expected ML churn inference"
    print("✅ Trajectory evaluation passed!")