from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from opspilot.context import build_tool_prune_removals, trim_for_model
from opspilot.llm import get_llm
from opspilot.state import PolicyVerdict, ResolutionState
from opspilot.tools.ops_tools import INVESTIGATION_TOOLS

INVESTIGATOR_PROMPT = (
    "You are OpsPilot's Operations Investigator. "
    "Use the available tools to verify order details and customer standing. "
    "Never guess amounts or statuses. Once you have all required facts, "
    "produce a concise internal factual brief."
)

# Internal database terms that must NEVER leak into customer-facing replies
FORBIDDEN_CUSTOMER_TERMS = (
    "flagged_high_risk",
    "prior_refunds_90d",
    "chargeback_history",
    "good_standing",
)


def investigate_node(state: ResolutionState) -> dict:
    """Phase 1 (ReAct): Gathers order and customer facts using call-time trimmed context."""
    llm_with_tools = get_llm(temperature=0.0).bind_tools(INVESTIGATION_TOOLS)

    safe_history = trim_for_model(state["messages"], max_tokens=3000)
    response = llm_with_tools.invoke(
        [SystemMessage(content=INVESTIGATOR_PROMPT), *safe_history]
    )

    if response.tool_calls:
        names = [tc["name"] for tc in response.tool_calls]
        trace = f"investigate: requested tools {names}"
    else:
        trace = "investigate: investigation complete, handed off to context compression"

    return {
        "messages": [response],
        "audit_trail": [trace],
    }


def route_after_investigate(
    state: ResolutionState,
) -> Literal["tools", "compress_context"]:
    """Route to ToolNode if tool_calls exist; otherwise move to Phase 2 compression."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return "compress_context"


def compress_context_node(state: ResolutionState) -> dict:
    """Phase 2 (Context Engineering): Distills findings and purges bulky tool messages."""
    messages = state["messages"]
    tool_facts = [
        f"- {msg.name}: {msg.content}"
        for msg in messages
        if isinstance(msg, ToolMessage)
    ]

    last_ai = messages[-1]
    investigator_brief = last_ai.text if isinstance(last_ai, AIMessage) else ""

    evidence_summary = (
        "VERIFIED TOOL FACTS:\n"
        + ("\n".join(tool_facts) if tool_facts else "- None")
        + "\n\nINVESTIGATOR BRIEF:\n"
        + investigator_brief
    )

    # Permanently remove intermediate tool-call & tool-result messages from state
    removals = build_tool_prune_removals(messages)

    return {
        "evidence_summary": evidence_summary,
        "messages": removals,
        "audit_trail": [
            f"compress_context: distilled {len(tool_facts)} tool payloads and "
            f"pruned {len(removals)} intermediate messages via RemoveMessage"
        ],
    }


def draft_resolution_node(state: ResolutionState) -> dict:
    """Phase 3a (Generator): Drafts or revises a customer-facing resolution email."""
    llm = get_llm(temperature=0.2)
    revision_num = state.get("revision_count", 0)

    customer_request = next(
        (m.text for m in state["messages"] if isinstance(m, HumanMessage)),
        "",
    )

    feedback = state.get("policy_feedback", "")
    if feedback:
        user_prompt = (
            f"Customer Request:\n{customer_request}\n\n"
            f"Verified Internal Evidence:\n{state['evidence_summary']}\n\n"
            f"Previous Draft (REJECTED):\n{state.get('draft_response', '')}\n\n"
            f"Mandatory Compliance Fixes:\n{feedback}\n\n"
            "Rewrite the customer reply to resolve EVERY compliance issue cleanly."
        )
    else:
        user_prompt = (
            f"Customer Request:\n{customer_request}\n\n"
            f"Verified Internal Evidence:\n{state['evidence_summary']}\n\n"
            "Write a clear, helpful customer support reply addressing their request."
        )

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a polite enterprise customer support specialist. "
                    "Write concise, accurate customer replies grounded strictly in the verified evidence."
                )
            ),
            HumanMessage(content=user_prompt),
        ]
    )

    return {
        "draft_response": response.text,
        "audit_trail": [f"draft_resolution: generated draft (attempt {revision_num + 1})"],
    }


def verify_policy_node(state: ResolutionState) -> dict:
    """Phase 3b (Evaluator): Hybrid deterministic Python rules + Gemini PolicyVerdict."""
    draft = state.get("draft_response", "")
    evidence = state.get("evidence_summary", "")
    ticket_id = state["ticket_id"]

    # Layer 1: Deterministic Python compliance checks (fast, zero hallucination risk)
    deterministic_violations: list[str] = []

    required_ref = f"Ref: {ticket_id}"
    if required_ref not in draft:
        deterministic_violations.append(
            f"Missing mandatory compliance footer '{required_ref}'."
        )

    leaked_terms = [term for term in FORBIDDEN_CUSTOMER_TERMS if term in draft.lower()]
    if leaked_terms:
        deterministic_violations.append(
            f"Leaked internal risk/CRM field names to customer: {leaked_terms}."
        )

    if "refund has been issued" in draft.lower() or "refund has been processed" in draft.lower():
        deterministic_violations.append(
            "Draft falsely claims a refund was already issued before approval."
        )

    # Layer 2: Gemini structured semantic verification
    verifier_llm = get_llm(temperature=0.0).with_structured_output(PolicyVerdict)
    llm_verdict: PolicyVerdict = verifier_llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a strict Enterprise Compliance Auditor reviewing a draft customer reply.\n"
                    "Policy rules:\n"
                    "1. All facts (order ID, amount, status) must match the Verified Evidence.\n"
                    "2. Any refund over $500 MUST explicitly state it is pending Tier-2 approval "
                    "and must NOT promise immediate payout.\n"
                    "3. Tone must be calm, empathetic, and free of internal risk jargon.\n"
                    "4. Do NOT invent extra rules beyond 1-3."
                )
            ),
            HumanMessage(
                content=(
                    f"Verified Evidence:\n{evidence}\n\n"
                    f"Draft Customer Reply:\n{draft}"
                )
            ),
        ]
    )

    all_violations = list(deterministic_violations)
    if not llm_verdict.passed:
        all_violations.extend(llm_verdict.violations)

    passed = len(all_violations) == 0
    current_revisions = state.get("revision_count", 0)

    if passed:
        return {
            "policy_passed": True,
            "policy_feedback": "",
            "final_status": "resolved",
            "audit_trail": ["verify_policy: PASSED all deterministic and semantic checks"],
        }

    feedback_lines = [f"- {v}" for v in all_violations]
    if llm_verdict.fix_instructions:
        feedback_lines.append(f"- Auditor guidance: {llm_verdict.fix_instructions}")

    return {
        "policy_passed": False,
        "policy_feedback": "\n".join(feedback_lines),
        "revision_count": current_revisions + 1,
        "audit_trail": [
            f"verify_policy: FAILED ({len(all_violations)} violations) -> "
            f"revision_count={current_revisions + 1}"
        ],
    }


def route_after_verification(
    state: ResolutionState,
) -> Literal["draft_resolution", "fallback_escalate", "__end__"]:
    """Bounded loop router: terminates on pass, retries up to max_revisions, else escalates."""
    if state.get("policy_passed", False):
        return END

    max_revisions = state.get("max_revisions", 2)
    if state.get("revision_count", 0) <= max_revisions:
        return "draft_resolution"

    return "fallback_escalate"


def fallback_escalate_node(state: ResolutionState) -> dict:
    """Graceful degradation node: runs when reflection retries are exhausted."""
    ticket_id = state["ticket_id"]
    safe_holding_reply = (
        f"Thank you for reaching out. Your request has been escalated to our "
        f"Tier-2 Operations Specialists for priority review, and a specialist will "
        f"follow up with you shortly.\n\nRef: {ticket_id}"
    )
    return {
        "draft_response": safe_holding_reply,
        "final_status": "escalated_for_human_review",
        "audit_trail": [
            "fallback_escalate: max_revisions exhausted; returned safe holding reply "
            "and queued ticket for human specialist review"
        ],
    }


def build_resolver_graph():
    """Compile the Module 3 OpsPilot Investigate -> Compress -> Reflect graph."""
    builder = StateGraph(ResolutionState)

    # Register nodes across all three phases
    builder.add_node("investigate", investigate_node)
    builder.add_node("tools", ToolNode(INVESTIGATION_TOOLS))
    builder.add_node("compress_context", compress_context_node)
    builder.add_node("draft_resolution", draft_resolution_node)
    builder.add_node("verify_policy", verify_policy_node)
    builder.add_node("fallback_escalate", fallback_escalate_node)

    # Phase 1: Cyclic ReAct investigation
    builder.add_edge(START, "investigate")
    builder.add_conditional_edges(
        "investigate",
        route_after_investigate,
        {
            "tools": "tools",
            "compress_context": "compress_context",
        },
    )
    builder.add_edge("tools", "investigate")

    # Phase 2 -> Phase 3 handoff
    builder.add_edge("compress_context", "draft_resolution")
    builder.add_edge("draft_resolution", "verify_policy")

    # Phase 3: Bounded reflection cycle with graceful fallback
    builder.add_conditional_edges(
        "verify_policy",
        route_after_verification,
        {
            "draft_resolution": "draft_resolution",
            "fallback_escalate": "fallback_escalate",
            END: END,
        },
    )
    builder.add_edge("fallback_escalate", END)

    return builder.compile()
