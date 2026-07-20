"""
nodes_escalation.py

Decides whether to hand off to a human based on:
1. A single very-low-confidence classification, OR
2. Too many consecutive failed/unknown turns in a row.

This node runs AFTER classify_intent, before routing to a handler --
it can override the flow and send the caller straight to a human
instead of into booking/reschedule/question.
"""

from app.graph.state import AgentState

LOW_CONFIDENCE_THRESHOLD = 0.5
MAX_FAILED_ATTEMPTS = 2


def check_escalation_node(state: AgentState) -> dict:
    confidence = state["confidence"]
    intent = state["intent"]

    # Count this turn as a "failure" if confidence is low OR intent is unknown
    is_failure = confidence < LOW_CONFIDENCE_THRESHOLD or intent == "unknown"

    if is_failure:
        new_failed_attempts = state.get("failed_attempts", 0) + 1
    else:
        new_failed_attempts = 0  # reset on any successful turn

    should_escalate = new_failed_attempts >= MAX_FAILED_ATTEMPTS

    return {
        "failed_attempts": new_failed_attempts,
        "escalate": should_escalate,
    }