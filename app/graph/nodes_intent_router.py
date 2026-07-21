"""
nodes_intent_router.py

Routing function: given the classified intent, returns the name of
the next node to run (a LangGraph "conditional edge").
"""

from app.graph.state import AgentState


def route_by_intent(state: AgentState) -> str:
    """
    Returned strings must match the node names registered in
    build_graph.py.
    """
    intent = state["intent"]

    if intent == "booking":
        return "handle_booking"
    elif intent == "reschedule":
        return "handle_reschedule"
    elif intent == "question":
        return "handle_question"
    elif intent == "goodbye":
        return "handle_goodbye"
    else:
        return "handle_unknown"
