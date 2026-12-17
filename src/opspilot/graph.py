from typing import Literal
from langgraph.graph import END, START, StateGraph

from opspilot.llm import get_llm
from opspilot.state import (
    TicketInput,
    TicketOutput,
    TriageClassification,
    TriageState,
)

HIGH_RISK_KEYWORDS = ("chargeback", "lawsuit", "attorney", "fraud", "unauthorized")
CONFIDENCE_THRESHOLD = 0.75


def normalize_ticket(state: TriageState) -> dict:
    """Node 1: Deterministic input cleanup and keyword pre-check (no LLM cost)."""
    cleaned = " ".join(state["raw_message"].strip().split())
    keyword_hits = [kw for kw in HIGH_RISK_KEYWORDS if kw in cleaned.lower()]

    trace_entry = (
        f"normalize_ticket: cleaned {len(cleaned)} chars; "
        f"risk_keywords={keyword_hits or 'none'}"
    )
    return {
        "normalized_message": cleaned,
        "requires_manual_escalation": bool(keyword_hits),
        "audit_trail": [trace_entry],
    }


def classify_ticket(state: TriageState) -> dict:
    """Node 2: Use Gemini structured output for semantic classification + deterministic policy check."""
    llm = get_llm(temperature=0.0).with_structured_output(TriageClassification)

    classification: TriageClassification = llm.invoke(
        [
            (
                "system",
                "You are an enterprise support triage classifier. "
                "Classify the ticket accurately and conservatively.",
            ),
            (
                "human",
                f"Ticket ID: {state['ticket_id']}\n"
                f"Customer Tier: {state['customer_tier']}\n"
                f"Message: {state['normalized_message']}",
            ),
        ]
    )

    # Combine deterministic pre-check + LLM risk + enterprise policy rules in Python
    must_escalate = (
        state.get("requires_manual_escalation", False)
        or classification.risk_level == "high"
        or classification.model_confidence < CONFIDENCE_THRESHOLD
        or (
            state["customer_tier"] == "enterprise"
            and classification.category == "refund"
        )
    )

    trace_entry = (
        f"classify_ticket: category={classification.category}, "
        f"risk={classification.risk_level}, "
        f"confidence={classification.model_confidence:.2f}, "
        f"escalate={must_escalate}"
    )
    return {
        "category": classification.category,
        "risk_level": classification.risk_level,
        "model_confidence": classification.model_confidence,
        "triage_summary": classification.triage_summary,
        "requires_manual_escalation": must_escalate,
        "audit_trail": [trace_entry],
    }


def route_by_risk(
    state: TriageState,
) -> Literal["escalate_high_risk", "assign_standard_queue"]:
    """Routing edge function: inspects state and returns the next node key."""
    if state["requires_manual_escalation"]:
        return "escalate_high_risk"
    return "assign_standard_queue"


def escalate_high_risk(state: TriageState) -> dict:
    """Node 3a: Route high-risk or low-confidence tickets to Tier-2 Risk Ops."""
    return {
        "recommended_queue": "tier2-risk-ops",
        "audit_trail": ["escalate_high_risk: assigned to tier2-risk-ops"],
    }


def assign_standard_queue(state: TriageState) -> dict:
    """Node 3b: Route standard tickets to their category-specific Tier-1 queue."""
    queue_name = f"tier1-{state['category']}"
    return {
        "recommended_queue": queue_name,
        "audit_trail": [f"assign_standard_queue: assigned to {queue_name}"],
    }


def build_triage_graph():
    """Assemble and compile the OpsPilot Module 1 StateGraph."""
    builder = StateGraph(
        TriageState,
        input_schema=TicketInput,
        output_schema=TicketOutput,
    )

    # Register nodes (actors)
    builder.add_node("normalize_ticket", normalize_ticket)
    builder.add_node("classify_ticket", classify_ticket)
    builder.add_node("escalate_high_risk", escalate_high_risk)
    builder.add_node("assign_standard_queue", assign_standard_queue)

    # Wire deterministic edges
    builder.add_edge(START, "normalize_ticket")
    builder.add_edge("normalize_ticket", "classify_ticket")

    # Wire conditional branch
    builder.add_conditional_edges(
        "classify_ticket",
        route_by_risk,
        {
            "escalate_high_risk": "escalate_high_risk",
            "assign_standard_queue": "assign_standard_queue",
        },
    )

    # Terminate both branches
    builder.add_edge("escalate_high_risk", END)
    builder.add_edge("assign_standard_queue", END)

    return builder.compile()
