from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
import operator

from langgraph.graph import StateGraph, END


# ---------------- STATE ---------------- #
class SupportState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    should_escalate: bool
    issue_type: str
    user_tier: str  # "vip" or "standard"


# ---------------- ROUTER ---------------- #
def route_by_tier(state: SupportState) -> str:
    """Route based on user tier."""
    if state.get("user_tier") == "vip":
        return "vip_path"
    return "standard_path"


# ---------------- NODES ---------------- #
def check_user_tier_node(state: SupportState):
    """Detect VIP or standard user."""
    first_message = state["messages"][0].content.lower()

    if "vip" in first_message or "premium" in first_message:
        return {"user_tier": "vip"}

    return {"user_tier": "standard"}


def vip_agent_node(state: SupportState):
    """VIP path: no escalation"""
    return {
        "should_escalate": False,
        "issue_type": "priority_support"
    }


def standard_agent_node(state: SupportState):
    """Standard path: escalate"""
    return {
        "should_escalate": True,
        "issue_type": "general_support"
    }


# ---------------- GRAPH ---------------- #
def build_graph():
    workflow = StateGraph(SupportState)

    workflow.add_node("check_tier", check_user_tier_node)
    workflow.add_node("vip_agent", vip_agent_node)
    workflow.add_node("standard_agent", standard_agent_node)

    workflow.set_entry_point("check_tier")

    workflow.add_conditional_edges(
        "check_tier",
        route_by_tier,
        {
            "vip_path": "vip_agent",
            "standard_path": "standard_agent",
        },
    )

    workflow.add_edge("vip_agent", END)
    workflow.add_edge("standard_agent", END)

    return workflow.compile()


# ---------------- MAIN ---------------- #
def main():
    graph = build_graph()

    print("\n--- VIP FLOW ---")
    vip_result = graph.invoke({
        "messages": [HumanMessage(content="I am a VIP customer, fix my issue")],
        "should_escalate": False,
        "issue_type": "",
        "user_tier": "",
    })

    print(vip_result) 

    print("User Tier:", vip_result.get("user_tier"))
    print("Escalate:", vip_result.get("should_escalate"))

    print("\n--- STANDARD FLOW ---")
    standard_result = graph.invoke({
        "messages": [HumanMessage(content="Check my order status")],
        "should_escalate": False,
        "issue_type": "",
        "user_tier": "",
    })

    print(standard_result)

    print("User Tier:", standard_result.get("user_tier"))
    print("Escalate:", standard_result.get("should_escalate"))


if __name__ == "__main__":
    main()