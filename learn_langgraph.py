# from typing import TypedDict, Annotated
from unittest import result

from typing_extensions import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.prebuilt.tool_node import ToolNode, tools_condition

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-5-nano-2025-08-07", temperature=0.9)


SYSTEM_PROMPT = SystemMessage(
    content="You are an expert medical AI assistant who can answer any medical questions "
            "and analyze medical images similar to a doctor. Solve using your own vision "
            "and reasoning and use tools to complement your reasoning. Make multiple tool "
            "calls in parallel or sequence as needed for comprehensive answers. "
            "Critically think about and criticize the tool outputs."
)



class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def pathology_classifier(state: State):
    """A tool that classifies a disease based on mammography x-ray symptoms."""
    # implement the logic to classify the disease based on the symptoms in the state
    return "Dummy classification result"
@tool
def pathology_segmenter(state: State):
    """A tool that segments a disease based on mammography x-ray symptoms."""
    # implement the logic to segment the disease based on the symptoms in the state
    return "Dummy segmentation result"
@tool
def pathology_measure_length(state: State):
    """A tool that measures the length of an abnormality in a mammography x-ray."""
    # implement the logic to measure the length of an abnormality in the state
    return "Dummy length measurement result"


if __name__ == "__main__":

    tools = [pathology_classifier, pathology_segmenter, pathology_measure_length]
    tool_node = ToolNode(tools=tools)

    # We bind the tools so the LLM knows they are available to use when the tools_condition is met.
    llm_with_tools = llm.bind_tools(tools)

    builder = StateGraph(State)

    def chat_llm(state: State):
        messages = [SYSTEM_PROMPT] + state["messages"]
        result = llm_with_tools.invoke(messages)
        return {"messages": [result]}

    builder.add_node("agent", chat_llm)
    builder.add_node("tools", tool_node)

    builder.add_conditional_edges("agent", tools_condition)

    builder.add_edge(START, "agent")
    builder.add_edge("tools", "agent")

    memory = MemorySaver()
    config = {"configurable": {"thread_id": "user_123"}}
    graph = builder.compile(checkpointer=memory)

    # Example usage of mammography xray analysis
    initial_state = {"messages": [{"role": "user", "content": "I have a mammography X-ray showing a 2cm dense mass. Please segment the abnormality, measure I have a mammography X-ray with a 2cm dense mass. Please perform a comprehensive diagnostic analysis of this finding and tell me what you see."}]}
    result = graph.invoke(initial_state, config=config)
    for message in result["messages"]:
        message.pretty_print()

        









    

