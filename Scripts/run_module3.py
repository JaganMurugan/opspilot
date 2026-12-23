from langchain_core.messages import HumanMessage

from opspilot.resolver import build_resolver_graph


def run_case(title: str, ticket_input: dict) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    graph = build_resolver_graph()

    # Still keep recursion_limit as the hard infrastructure safety net
    config = {"recursion_limit": 20}

    final_state = None
    for step_num, snapshot in enumerate(
        graph.stream(ticket_input, config=config, stream_mode="values"),
        start=1,
    ):
        final_state = snapshot
        latest_audit = snapshot["audit_trail"][-1] if snapshot.get("audit_trail") else "init"
        msg_types = [type(m).__name__ for m in snapshot.get("messages", [])]
        print(
            f"Superstep {step_num:02d} | msgs={len(msg_types)} {msg_types} | {latest_audit}"
        )

    assert final_state is not None
    print(f"\nFINAL STATUS: {final_state['final_status']}")
    print(f"REVISIONS USED: {final_state.get('revision_count', 0)} / {final_state['max_revisions']}")
    print(f"\nFINAL CUSTOMER REPLY:\n{'-' * 40}\n{final_state['draft_response']}\n{'-' * 40}")


def main() -> None:
    graph = build_resolver_graph()
    print("=== MODULE 3 MERMAID TOPOLOGY ===")
    print(graph.get_graph().draw_mermaid())

    # Case A: Normal reflection loop (Attempt 1 misses 'Ref: TKT-3001',
    # verify_policy catches it, Attempt 2 self-corrects and passes!)
    run_case(
        "CASE A: BOUNDED REFLECTION SELF-CORRECTION (max_revisions=2)",
        {
            "ticket_id": "TKT-3001",
            "customer_tier": "enterprise",
            "max_revisions": 2,
            "revision_count": 0,
            "messages": [
                HumanMessage(
                    content=(
                        "Hi team, we're following up on order ORD-102 ($1,250). "
                        "Can you confirm our refund status and when we'll get the money back?"
                    )
                )
            ],
        },
    )

    # Case B: Zero revisions permitted -> proves graceful fallback_escalate
    # fires cleanly instead of raising GraphRecursionError
    run_case(
        "CASE B: GRACEFUL FALLBACK ESCALATION (max_revisions=0)",
        {
            "ticket_id": "TKT-3002",
            "customer_tier": "standard",
            "max_revisions": 0,
            "revision_count": 0,
            "messages": [
                HumanMessage(
                    content=(
                        "Order ORD-103 hasn't arrived yet. Check my order and account "
                        "and tell me what's going on."
                    )
                )
            ],
        },
    )


if __name__ == "__main__":
    main()
