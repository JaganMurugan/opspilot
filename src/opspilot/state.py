import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class TicketInput(TypedDict):
    """Public input schema: the exact contract callers provide."""

    ticket_id: str
    customer_tier: Literal["standard", "enterprise"]
    raw_message: str


class TicketOutput(TypedDict):
    """Public output schema: the filtered result returned by invoke()."""

    ticket_id: str
    category: Literal["billing", "refund", "technical", "account_access"]
    risk_level: Literal["low", "medium", "high"]
    recommended_queue: str
    triage_summary: str
    audit_trail: Annotated[list[str], operator.add]


class TriageState(TicketInput, TicketOutput, total=False):
    """Full internal graph state shared by all nodes."""

    normalized_message: str
    model_confidence: float
    requires_manual_escalation: bool


class TriageClassification(BaseModel):
    """Strict runtime schema for Gemini's structured output."""

    category: Literal["billing", "refund", "technical", "account_access"] = Field(
        description="Primary operational category of the customer's issue."
    )
    risk_level: Literal["low", "medium", "high"] = Field(
        description=(
            "Business risk level. Use 'high' for large refunds, chargebacks, "
            "legal threats, security/lockout issues, or enterprise SLA breaches."
        )
    )
    model_confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence in this classification, from 0.0 to 1.0.",
    )
    triage_summary: str = Field(
        description="One-sentence factual summary of the customer's request."
    )

class InvestigatorState(TypedDict):
    """State for cyclic ReAct Investigator agent."""

    ticket_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls_made: Annotated[int, operator.add]

class PolicyVerdict(BaseModel):
    """Structured compliance verdict returned by Gemini's Policy Verifier."""

    passed: bool = Field(
        description=(
            "True ONLY if the draft is factually grounded in evidence_summary, "
            "follows refund approval limits, and uses professional customer-safe wording."
        )
    )
    violations: list[str] = Field(
        default_factory=list,
        description="Concrete list of policy violations found. Empty if passed is True.",
    )
    fix_instructions: str = Field(
        default="",
        description="Short, specific instructions telling the drafter exactly how to fix the violations.",
    )


class ResolutionState(TypedDict, total=False):
    """State for Investigate -> Compress -> Bounded Draft/Verify Reflection."""

    ticket_id: str
    customer_tier: Literal["standard", "enterprise"]
    messages: Annotated[list[AnyMessage], add_messages]
    evidence_summary: str
    draft_response: str
    policy_passed: bool
    policy_feedback: str
    revision_count: int
    max_revisions: int
    final_status: Literal["resolved", "escalated_for_human_review"]
    audit_trail: Annotated[list[str], operator.add]
