from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from opspilot.investigator import (
    build_manual_investigator_graph,
    build_prebuilt_investigator_graph,
)


def inspect_run(title: str, graph, query: str, recursion_limit: int = 10) -> None:
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")

    initial_state = {
        "ticket_id": "TKT-2042",
        "messages": [HumanMessage(content=query)],
        "tool_calls_made": 0,
    }
    # CRITICAL: recursion_limit is a top-level config key, NOT inside "configurable"
    config = {"recursion_limit": recursion_limit}

    final_messages = []
    total_tool_calls = 0

    for step_num, update in enumerate(
        graph.stream(initial_state, config=config, stream_mode="updates"), start=1
    ):
        for node_name, delta in update.items():
            print(f"\n--- Superstep {step_num} | Node: {node_name} ---")
            if "tool_calls_made" in delta:
                total_tool_calls += delta["tool_calls_made"]

            for msg in delta.get("messages", []):
                final_messages.append(msg)
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    print("  [AIMessage -> tool_calls requested]:")
                    for tc in msg.tool_calls:
                        print(f"    - {tc['name']}({tc['args']}) [id={tc['id']}]")
                elif isinstance(msg, ToolMessage):
                    print(
                        f"  [ToolMessage <- {msg.name} | id={msg.tool_call_id}]: "
                        f"{msg.content}"
                    )
                elif isinstance(msg, AIMessage):
                    # Use msg.text (not msg.content) for Gemini 3+ content-block safety
                    print(f"  [AIMessage -> FINAL ANSWER]:\n{msg.text}")

    print(f"\nTracked tool_calls_made delta sum: {total_tool_calls}")


def main() -> None:
    query = (
        "Customer says order ORD-102 is still waiting on a refund. "
        "Please check the order status AND verify the customer's account standing "
        "and refund history so I know if this is low risk."
    )

    # 1. Run our manual from-scratch ReAct loop
    manual_graph = build_manual_investigator_graph()
    print("=== MERMAID TOPOLOGY (MANUAL) ===")
    print(manual_graph.get_graph().draw_mermaid())
    inspect_run("1. MANUAL ReAct GRAPH", manual_graph, query, recursion_limit=10)

    # 2. Run the prebuilt ToolNode + tools_condition version
    prebuilt_graph = build_prebuilt_investigator_graph()
    inspect_run("2. PREBUILT ToolNode GRAPH", prebuilt_graph, query, recursion_limit=10)

    # 3. Deliberately trip GraphRecursionError to see the safety net work
    print(f"\n{'=' * 65}\n3. TESTING recursion_limit GUARD (limit=2)\n{'=' * 65}")
    try:
        manual_graph.invoke(
            {
                "ticket_id": "TKT-2042",
                "messages": [HumanMessage(content=query)],
                "tool_calls_made": 0,
            },
            config={"recursion_limit": 2},
        )
    except GraphRecursionError as exc:
        print(f"[OK] Caught expected safety ceiling: {exc}")


if __name__ == "__main__":
    main()
