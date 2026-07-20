"""
nodes_start_router.py

This routing function runs at the very START of every turn, BEFORE
intent classification. Its job: check if we're already in the middle
of a multi-turn flow (like booking). If so, skip classification
entirely and go straight back into that flow's handler -- because
the caller's message should be interpreted as an ANSWER to what we
just asked, not as a brand new, standalone request.

If we're not currently in any flow, proceed to classify_intent as
normal, since this is effectively a fresh request.
"""

from app.graph.state import AgentState


def route_start(state: AgentState) -> str:
    current_flow = state.get("current_flow")

    if current_flow == "booking":
        return "handle_booking"
    elif current_flow == "reschedule":
        return "handle_reschedule"

    return "classify_intent"