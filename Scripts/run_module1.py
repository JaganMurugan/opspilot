import json
from opspilot.graph import build_triage_graph


def main() -> None:
    graph = build_triage_graph()

    print("=== 1. COMPILED MERMAID TOPOLOGY ===")
    print(graph.get_graph().draw_mermaid())

    print("\n=== 2. PREGEL CHANNELS CREATED UNDER THE HOOD ===")
    print(list(graph.channels.keys()))

    # Case A: High-risk Enterprise Refund (watch step-by-step updates)
    high_risk_ticket = {
        "ticket_id": "TKT-9001",
        "customer_tier": "enterprise",
        "raw_message": "   Our annual invoice was double billed for $14,500. "
        "If not refunded today, finance will initiate a chargeback.   ",
    }

    print("\n=== 3. STREAMING SUPERSTEP UPDATES (HIGH-RISK TICKET) ===")
    for step_num, update in enumerate(
        graph.stream(high_risk_ticket, stream_mode="updates"), start=1
    ):
        print(f"\n--- Superstep {step_num} ---")
        print(json.dumps(update, indent=2))

    # Case B: Standard Technical Issue (inspect filtered output_schema)
    standard_ticket = {
        "ticket_id": "TKT-9002",
        "customer_tier": "standard",
        "raw_message": "How do I reset my API webhook secret in the dashboard?",
    }

    print("\n=== 4. FINAL FILTERED OUTPUT VIA invoke() (STANDARD TICKET) ===")
    final_output = graph.invoke(standard_ticket)
    print(json.dumps(final_output, indent=2))

    # Verify private internal channels were stripped by TicketOutput
    assert "normalized_message" not in final_output
    assert "model_confidence" not in final_output
    assert "requires_manual_escalation" not in final_output
    print("\n[OK] Verified: internal state keys are excluded from TicketOutput.")


if __name__ == "__main__":
    main()
