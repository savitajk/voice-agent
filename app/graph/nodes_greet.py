"""
nodes_greet.py

First node in the graph. Adds the canned opening greeting to the
conversation. Runs once, before any caller input, so it needs no LLM.
"""

from app.graph.state import AgentState


def greet_node(state: AgentState) -> dict:
    greeting = "Thanks for calling Sunrise Family Clinic! How can I help you today?"

    updated_messages = state["messages"] + [
        {"role": "agent", "content": greeting}
    ]

    return {
        "messages": updated_messages,
        "agent_response": greeting,
    }
