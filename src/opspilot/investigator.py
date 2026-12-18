import json
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from opspilot.llm import get_llm
from opspilot.state import InvestigatorState
from opspilot.tools.ops_tools import INVESTIGATION_TOOLS

INVESTIGATOR_SYSTEM_PROMPT = (
    "You are OpsPilot's Operations Investigator. "
    "Use the available tools to gather factual evidence about orders and customer history "
    "before answering. Never guess order amounts, delivery dates, or customer standing. "
    "Once you have verified all relevant facts, provide a concise, structured findings brief."
)

# Fast lookup map used by our manual executor node
TOOLS_BY_NAME = {t.name: t for t in INVESTIGATION_TOOLS}


def call_model(state: InvestigatorState) -> dict:
    """Reasoning node: invokes Gemini with bound tool schemas."""
    llm_with_tools = get_llm(temperature=0.0).bind_tools(INVESTIGATION_TOOLS)

    # Prepend SystemMessage at invocation time instead of storing it in state["messages"]
    prompt_messages = [
        SystemMessage(content=INVESTIGATOR_SYSTEM_PROMPT),
        *state["messages"],
    ]
    response = llm_with_tools.invoke(prompt_messages)

    # Return only the new AIMessage; add_messages appends it to state["messages"]
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# PART A: Manual Tool Execution & Manual Routing (Zero Magic)
# ---------------------------------------------------------------------------


def manual_tool_executor(state: InvestigatorState) -> dict:
    """Action node built from scratch: executes every tool_call in the last AIMessage."""
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return {"messages": [], "tool_calls_made": 0}

    tool_messages: list[ToolMessage] = []

    for call in last_message.tool_calls:
        tool_name = call["name"]
        tool_args = call["args"]
        tool_call_id = call["id"]

        selected_tool = TOOLS_BY_NAME.get(tool_name)
        if selected_tool is None:
            # Handle hallucinated tool names gracefully so the LLM can self-correct
            output = json.dumps({"error": f"Unknown tool '{tool_name}'."})
        else:
            try:
                output = selected_tool.invoke(tool_args)
            except Exception as exc:
                # Never let an unexpected tool crash kill the whole agent turn blindly
                output = json.dumps(
                    {"error": f"Tool '{tool_name}' failed: {type(exc).__name__}: {exc}"}
                )

        # CRITICAL: tool_call_id MUST match call["id"] from the AIMessage
        tool_messages.append(
            ToolMessage(
                content=str(output),
                name=tool_name,
                tool_call_id=tool_call_id,
            )
        )

    return {
        "messages": tool_messages,
        "tool_calls_made": len(tool_messages),
    }


def should_continue(state: InvestigatorState) -> Literal["manual_tools", "__end__"]:
    """Manual conditional router: loops to tools if tool_calls exist, otherwise ends."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "manual_tools"
    return END


def build_manual_investigator_graph():
    """Assemble the ReAct loop using our explicit manual executor and router."""
    builder = StateGraph(InvestigatorState)

    builder.add_node("call_model", call_model)
    builder.add_node("manual_tools", manual_tool_executor)

    builder.add_edge(START, "call_model")
    builder.add_conditional_edges(
        "call_model",
        should_continue,
        {
            "manual_tools": "manual_tools",
            END: END,
        },
    )
    # The cycle edge: feeds ToolMessages back to the LLM for the next Reason step
    builder.add_edge("manual_tools", "call_model")

    return builder.compile()


# ---------------------------------------------------------------------------
# PART B: Equivalent Graph Using Prebuilt ToolNode & tools_condition
# ---------------------------------------------------------------------------


def build_prebuilt_investigator_graph():
    """Assemble the same ReAct loop using LangGraph's built-in ToolNode & tools_condition."""
    builder = StateGraph(InvestigatorState)

    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(INVESTIGATION_TOOLS))

    builder.add_edge(START, "call_model")
    # tools_condition returns "tools" if last AIMessage has tool_calls, else END
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")

    return builder.compile()
