"""
build_graph.py

Builds the LangGraph state graph: each turn routes through intent
classification and an escalation check before dispatching to a handler.
The greeting runs once, separately, at the start of the call.
"""

from langgraph.graph import StateGraph, START, END
from app.graph.state import AgentState
from app.graph.nodes_intent import classify_intent_node
from app.graph.nodes_intent_router import route_by_intent
from app.graph.nodes_handlers import (
    handle_booking_node,
    handle_reschedule_node,
    handle_question_node,
    handle_unknown_node,
    handle_escalation_node,
    handle_goodbye_node,
)
from app.graph.nodes_start_router import route_start
from app.graph.nodes_escalation import check_escalation_node


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent_node)
    graph.add_node("handle_booking", handle_booking_node)
    graph.add_node("handle_reschedule", handle_reschedule_node)
    graph.add_node("handle_question", handle_question_node)
    graph.add_node("handle_unknown", handle_unknown_node)
    graph.add_node("check_escalation", check_escalation_node)
    graph.add_node("handle_escalation", handle_escalation_node)
    graph.add_node("handle_goodbye", handle_goodbye_node)

    graph.add_conditional_edges(START, route_start)

    # classify_intent must have exactly one outgoing edge. check_escalation
    # is the single gatekeeper that decides escalate vs. falling through to
    # route_by_intent -- two competing conditional edges here would make
    # LangGraph fire both branches instead of choosing one.
    graph.add_edge("classify_intent", "check_escalation")

    graph.add_conditional_edges(
    "check_escalation",
    lambda state: "escalate" if state["escalate"] else route_by_intent(state),
    {
        "escalate": "handle_escalation",
        "handle_booking": "handle_booking",
        "handle_reschedule": "handle_reschedule",
        "handle_question": "handle_question",
        "handle_unknown": "handle_unknown",
        "handle_goodbye": "handle_goodbye",
    },
)
    graph.add_edge("handle_booking", END)
    graph.add_edge("handle_reschedule", END)
    graph.add_edge("handle_question", END)
    graph.add_edge("handle_unknown", END)
    graph.add_edge("handle_escalation", END)
    graph.add_edge("handle_goodbye", END)

    return graph.compile()


def run_call_loop():
    """
    Simulates one phone call, turn by turn, using your terminal as
    the "caller" typing responses, and printing the agent's reactions.
    """
    from app.graph.nodes_greet import greet_node

    app_graph = build_graph()

    state = {
        "messages": [],
        "intent": None,
        "current_flow": None,
        "booking_day": None,
        "caller_name": None,
        "identity_verified": False,
        "confidence": 0.0,
        "failed_attempts": 0,
        "escalate": False,
        "agent_response": "",
        "end_call": False,
    }

    # Greeting runs once, directly, since it doesn't need caller input.
    greet_update = greet_node(state)
    state.update(greet_update)
    print(f"AGENT: {state['agent_response']}")

    while True:
        caller_input = input("YOU (caller): ").strip()

        if not caller_input:
            print("AGENT: Sorry, I didn't catch that — could you say that again?")
            continue

        if caller_input.lower() in ("quit", "exit"):
            print("Call ended.")
            break

        state["messages"] = state["messages"] + [
            {"role": "caller", "content": caller_input}
        ]

        state = app_graph.invoke(state)

        print(f"[Agent understood intent = '{state['intent']}', "
              f"confidence = {state['confidence']}, "
              f"failed_attempts = {state['failed_attempts']}]")

        print(f"AGENT: {state['agent_response']}")

        if state["escalate"]:
            print("Call transferred to human agent. Ending simulation.")
            break


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    run_call_loop()
