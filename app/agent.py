"""
Multi-agent IT support workflow.
Same LangGraph state machine as the original notebook:
intake -> knowledge -> detection -> workflow -> escalation
"""

import operator
import random
from datetime import datetime
from typing import Annotated, Dict, List, Literal, TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph

from app.rag import RAGKnowledgeBase

rag_system = RAGKnowledgeBase()


class ITSupportState(TypedDict):
    user_input: str
    use_case: Literal["phishing", "password_reset", "software_support"]

    request_type: str
    extracted_info: Dict
    priority: str

    retrieved_documents: List[str]
    rag_context: str
    recommendations: List[str]

    threat_level: str
    risk_score: int
    analysis_result: str

    ticket_id: str
    automated_actions: List[str]
    workflow_status: str

    needs_escalation: bool
    escalation_team: str
    escalation_id: str

    final_response: str

    timestamp: str
    messages: Annotated[List[AIMessage], operator.add]


# NOTE: this is intentionally a thin stand-in for a real MCP
# integration. It returns a formatted string rather than calling
# out to an actual tool/context server.
def mcp_do_action(team: str, message: str) -> str:
    return f"[MCP] Action executed for {team}: {message}"


def intake_agent(state: ITSupportState) -> ITSupportState:
    text = state["user_input"].lower()

    if "phish" in text or "suspicious" in text:
        state["use_case"] = "phishing"
        state["priority"] = "high"
    elif "password" in text or "reset" in text:
        state["use_case"] = "password_reset"
        state["priority"] = "medium"
    else:
        state["use_case"] = "software_support"
        state["priority"] = "medium"

    state["request_type"] = state["use_case"]
    state["extracted_info"] = {"keywords": text.split()}
    return state


def knowledge_agent(state: ITSupportState) -> ITSupportState:
    docs, context = rag_system.query(state["use_case"], state["user_input"])
    state["retrieved_documents"] = docs
    state["rag_context"] = context

    if state["use_case"] == "phishing":
        state["recommendations"] = ["Do not click links", "Forward to IT Security"]
    elif state["use_case"] == "password_reset":
        state["recommendations"] = ["Use reset portal", "Check email for reset link"]
    else:
        state["recommendations"] = ["Restart app", "Update software"]

    return state


def detection_agent(state: ITSupportState) -> ITSupportState:
    if state["use_case"] == "phishing":
        state["threat_level"] = "high"
        state["risk_score"] = 80
        state["analysis_result"] = "Likely phishing attempt."
    else:
        state["threat_level"] = "low"
        state["risk_score"] = 10
        state["analysis_result"] = "Standard IT request."

    return state


def workflow_agent(state: ITSupportState) -> ITSupportState:
    prefix = {"phishing": "SEC", "password_reset": "PWD", "software_support": "SW"}
    state["ticket_id"] = f"{prefix[state['use_case']]}-{random.randint(1000, 9999)}"
    state["automated_actions"] = ["Ticket created", "Workflow started"]
    state["workflow_status"] = "In progress"
    return state


def escalation_agent(state: ITSupportState) -> ITSupportState:
    if state["risk_score"] > 50:
        state["needs_escalation"] = True
        state["escalation_team"] = "IT Security Team"
        state["escalation_id"] = f"ESC-{random.randint(10000, 99999)}"
        state["final_response"] = mcp_do_action(state["escalation_team"], state["user_input"])
    else:
        state["needs_escalation"] = False
        state["final_response"] = "Issue resolved automatically."

    return state


def build_graph():
    graph = StateGraph(ITSupportState)
    graph.add_node("intake", intake_agent)
    graph.add_node("knowledge", knowledge_agent)
    graph.add_node("detection", detection_agent)
    graph.add_node("workflow", workflow_agent)
    graph.add_node("escalation", escalation_agent)

    graph.set_entry_point("intake")
    graph.add_edge("intake", "knowledge")
    graph.add_edge("knowledge", "detection")
    graph.add_edge("detection", "workflow")
    graph.add_edge("workflow", "escalation")
    graph.add_edge("escalation", END)

    return graph.compile()


it_graph = build_graph()


def run_it_support(user_text: str) -> dict:
    state: ITSupportState = {
        "user_input": user_text,
        "use_case": "software_support",
        "request_type": "",
        "priority": "",
        "extracted_info": {},
        "retrieved_documents": [],
        "rag_context": "",
        "recommendations": [],
        "threat_level": "",
        "risk_score": 0,
        "analysis_result": "",
        "ticket_id": "",
        "automated_actions": [],
        "workflow_status": "",
        "needs_escalation": False,
        "escalation_team": "",
        "escalation_id": "",
        "final_response": "",
        "timestamp": datetime.now().isoformat(),
        "messages": [],
    }
    return it_graph.invoke(state)