"""
nodes_extract.py

Extracts and resolves a date reference (e.g. "next Monday") from the
caller's latest message into a normalized date string, using
structured output.
"""

from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from app.graph.state import AgentState
from datetime import date


class DateExtraction(BaseModel):
    date_text: str = Field(
        description="The ACTUAL resolved date, e.g. 'July 20, 2026' or 'June 18, 2026'. Always resolve relative terms like 'next Monday' into a real calendar date using today's date. If no date is mentioned, return an empty string."
    )
    is_clear: bool = Field(
        description="True if the caller gave an unambiguous date, False if it's vague or missing"
    )



def extract_date_node(state: AgentState) -> dict:
    caller_messages = [m for m in state["messages"] if m["role"] == "caller"]
    latest_message = caller_messages[-1]["content"] if caller_messages else ""

    today = date.today().strftime("%A, %B %d, %Y")  # e.g. "Wednesday, July 16, 2026"

    llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
    structured_llm = llm.with_structured_output(DateExtraction)

    prompt = f"""Today's date is {today}.
Extract the date the caller is referring to from this message, resolving
any relative references (like "next Monday" or "tomorrow") into an actual
date based on today's date.

Caller said: "{latest_message}"
"""

    result: DateExtraction = structured_llm.invoke(prompt)

    return {
        "date_text": result.date_text,
        "date_is_clear": result.is_clear,
    }