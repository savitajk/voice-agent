"""
nodes_intent.py

Classifies the caller's latest message into one of a fixed set of
intents, with a confidence score, using structured output.
"""

from pydantic import BaseModel, Field
from typing import Literal
from langchain_anthropic import ChatAnthropic
from app.graph.state import AgentState


# Literal[...] constrains Claude to exactly these categories via
# structured output -- it cannot invent a 6th intent.
class IntentClassification(BaseModel):
    intent: Literal["booking", "question", "reschedule", "goodbye", "unknown"] = Field(
        description="The caller's primary intent for this call"
    )
    confidence: float = Field(
        description="Confidence in this classification, from 0.0 to 1.0"
    )
    reasoning: str = Field(
        description="One short sentence explaining why you chose this intent"
    )


def classify_intent_node(state: AgentState) -> dict:
    caller_messages = [m for m in state["messages"] if m["role"] == "caller"]
    latest_message = caller_messages[-1]["content"] if caller_messages else ""

    llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)  # deterministic classification
    structured_llm = llm.with_structured_output(IntentClassification)

    prompt = f"""You are a clinic front-desk intent classifier.
Classify the caller's message into exactly one intent category:

- booking: caller wants to schedule a new appointment
- reschedule: caller wants to change an existing appointment
- question: caller is asking about clinic policy, hours, insurance, pricing, etc.
- goodbye: caller is ending the conversation or indicating they have nothing else to add
  (e.g. "that's it, thank you", "no that's all", "okay bye", "nothing else", "I'm all set")
- unknown: caller's intent is unclear or doesn't fit the above

Caller said: "{latest_message}"
"""

    result: IntentClassification = structured_llm.invoke(prompt)

    return {
        "intent": result.intent,
        "confidence": result.confidence,
    }