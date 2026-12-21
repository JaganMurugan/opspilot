from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.messages.utils import (
    count_tokens_approximately,
    trim_messages,
)


def trim_for_model(
    messages: list[AnyMessage],
    *,
    max_tokens: int = 3000,
) -> list[AnyMessage]:
    """Ephemeral call-time trim: limits what Gemini reads without mutating state."""
    if not messages:
        return []

    trimmed = trim_messages(
        messages,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=max_tokens,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )

    # Defensive guard: if a single HumanMessage + tool burst exceeded max_tokens,
    # start_on="human" can return an empty list. Fall back to preserving the latest HumanMessage.
    if not trimmed:
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return [msg]
        return messages[-1:]

    return trimmed


def build_tool_prune_removals(messages: list[AnyMessage]) -> list[RemoveMessage]:
    """Build RemoveMessage tombstones for all completed tool-call / tool-result pairs.

    Removes AIMessage(tool_calls) AND ToolMessage objects atomically so we never
    leave an orphaned ToolMessage or an unanswered tool_call_id in state.
    """
    removals: list[RemoveMessage] = []

    for msg in messages:
        if msg.id is None:
            continue

        is_tool_request = isinstance(msg, AIMessage) and bool(msg.tool_calls)
        is_tool_result = isinstance(msg, ToolMessage)

        if is_tool_request or is_tool_result:
            removals.append(RemoveMessage(id=msg.id))

    return removals
