"""
nodes_handlers.py

Placeholder nodes for each intent path. Each one just adds a canned
response for now -- we'll replace these with real logic (calendar
booking, RAG lookups, etc.) in upcoming steps. Building the branching
skeleton first, then filling in real behavior, keeps each step small.
"""

from app.graph.state import AgentState
from app.graph.nodes_extract import extract_date_node

from app.graph.nodes_extract import extract_date_node
from app.tools.calendar_tool import check_availability, book_slot

from app.rag.retriever import retrieve_relevant_chunks
from langchain_anthropic import ChatAnthropic


def handle_booking_node(state: AgentState) -> dict:
    step = state.get("flow_step")

    # STEP 1: Just entered booking flow -- ask for a day
    if state.get("current_flow") != "booking":
        response = "Great, let's get you booked in. What day works for you?"
        return {
            "messages": state["messages"] + [{"role": "agent", "content": response}],
            "agent_response": response,
            "current_flow": "booking",
            "flow_step": "awaiting_day",
        }

    # STEP 2: We asked for a day -- extract it, then check the calendar
    if step == "awaiting_day":
        extraction = extract_date_node(state)

        if not extraction["date_is_clear"]:
            response = "Sorry, I didn't catch a clear date — could you say that again?"
            return {
                "messages": state["messages"] + [{"role": "agent", "content": response}],
                "agent_response": response,
                # stay on same step, ask again
            }

        requested_day = extraction["date_text"]

        availability = check_availability(requested_day)  # mock tool call, not LLM-invented

        if not availability["available"]:
            response = f"Unfortunately {requested_day} is fully booked. Would another day work?"
            return {
                "messages": state["messages"] + [{"role": "agent", "content": response}],
                "agent_response": response,
                # stay on same step, ask again
            }

        # Date is available -- actually "book" it
        book_slot(requested_day)
        response = f"Perfect, you're booked in for {requested_day}. Anything else I can help with?"
        return {
            "messages": state["messages"] + [{"role": "agent", "content": response}],
            "agent_response": response,
            "current_flow": None,
            "flow_step": None,
            "booking_day": requested_day,
        }

def handle_reschedule_node(state: AgentState) -> dict:
    caller_messages = [m for m in state["messages"] if m["role"] == "caller"]
    latest_caller_message = caller_messages[-1]["content"] if caller_messages else ""

    step = state.get("flow_step")

    # STEP 1: We just entered this flow -- ask which appointment
    if state.get("current_flow") != "reschedule":
        response = "No problem, let's find you a new time. Which appointment would you like to change?"
        return {
            "messages": state["messages"] + [{"role": "agent", "content": response}],
            "agent_response": response,
            "current_flow": "reschedule",
            "flow_step": "awaiting_new_date",
            "appointment_reference": latest_caller_message,  # will refine this later with real lookup
        }

    # STEP 2: We're waiting for the new date -- extract it properly
    if step == "awaiting_new_date":
        extraction = extract_date_node(state)

        if not extraction["date_is_clear"]:
            response = "Sorry, I didn't catch a clear date — could you tell me the new date again?"
            return {
                "messages": state["messages"] + [{"role": "agent", "content": response}],
                "agent_response": response,
                # stay on the same step, ask again
            }

        new_day = extraction["date_text"]
        response = f"Got it, I've rescheduled your appointment to {new_day}. Anything else?"
        return {
            "messages": state["messages"] + [{"role": "agent", "content": response}],
            "agent_response": response,
            "current_flow": None,
            "flow_step": None,
            "new_day": new_day,
        }


def handle_question_node(state: AgentState) -> dict:
    caller_messages = [m for m in state["messages"] if m["role"] == "caller"]
    latest_message = caller_messages[-1]["content"] if caller_messages else ""

    # 1. Retrieve relevant policy chunks
    chunks = retrieve_relevant_chunks(latest_message, k=3)
    context = "\n\n".join(chunks)

    # 2. Ask Claude to answer, grounded in that context
    llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

    prompt = f"""You are a clinic receptionist answering a caller's question.
Use ONLY the information in the context below to answer. If the context
doesn't contain the answer, say you're not sure and offer to have someone
call them back -- do not make anything up.

Context:
{context}

Caller's question: {latest_message}

Give a short, natural-sounding spoken answer (1-2 sentences)."""

    response = llm.invoke(prompt)

    return {
        "messages": state["messages"] + [{"role": "agent", "content": response.content}],
        "agent_response": response.content,
        "current_flow": None,  # question-answering is one-shot, not multi-turn
    }


def handle_unknown_node(state: AgentState) -> dict:
    response = "I'm not sure I understood — could you tell me a bit more about what you need?"
    return {
        "messages": state["messages"] + [{"role": "agent", "content": response}],
        "agent_response": response,
    }

def handle_escalation_node(state: AgentState) -> dict:
    response = "I want to make sure you get the right help — let me connect you with one of our team members now."
    return {
        "messages": state["messages"] + [{"role": "agent", "content": response}],
        "agent_response": response,
        "escalate": True,  # stays true so build_graph.py's loop can detect and end the call
    }

def handle_goodbye_node(state: AgentState) -> dict:
    response = "Thanks for calling Sunrise Family Clinic — have a great day!"
    return {
        "messages": state["messages"] + [{"role": "agent", "content": response}],
        "agent_response": response,
        "current_flow": None,
        "end_call": True,   # NEW: signals the voice server to hang up after speaking this
    }