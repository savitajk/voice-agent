"""
state.py

This file defines the "State" of our agent — think of it as a shared
notepad that gets passed between every node in our LangGraph flow.
"""

from typing import TypedDict, List, Optional


class AgentState(TypedDict):
    messages: List[dict]
    intent: Optional[str]
    current_flow: Optional[str]
    flow_step: Optional[str]        # which step within the current flow
    appointment_reference: Optional[str]  # which existing appointment (reschedule)
    booking_day: Optional[str]
    new_day: Optional[str]          # the new date for reschedule
    date_text: Optional[str]
    date_is_clear: Optional[bool]
    caller_name: Optional[str]
    identity_verified: bool
    confidence: float
    failed_attempts: int          # consecutive low-confidence/unknown turns
    escalate: bool
    agent_response: str
    end_call: bool