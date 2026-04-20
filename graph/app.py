
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
import operator
from langchain_core.prompts import ChatPromptTemplate
import os


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]


llm = ChatGroq(
    groq_api_key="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",
    model="llama-3.1-8b-instant"
)

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    return f"The weather in {city} is sunny (dummy data)."


refine_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Refine the response to be clear, user-friendly, and conversational.Be stick with the content alone"),
    ("human", "User query: {query}"),
    ("assistant", "Raw response: {response}")
])


tools = [get_weather]
llm_with_tools = llm.bind_tools(tools)


def agent_node(state: AgentState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def tool_node(state: AgentState):
    last_message = state["messages"][-1]

    tool_calls = last_message.tool_calls
    results = []

    for call in tool_calls:
        tool_name = call["name"]
        tool_args = call["args"]

        if tool_name == "get_weather":
            result = get_weather.invoke(tool_args)
            results.append(AIMessage(content=result))

    return {"messages": results}


def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tool"
    return END


def refine_response(state: AgentState):
    messages = state["messages"]

    last_response = messages[-1].content
    user_query = messages[0].content

    prompt = refine_prompt.invoke({
        "query": user_query,
        "response": last_response
    })

    refined = llm.invoke(prompt)

    return {"messages": [AIMessage(content=refined.content)]}



graph = StateGraph(AgentState)

graph.add_node("agent", agent_node)
graph.add_node("tool", tool_node)
graph.add_node("refiner", refine_response)

graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tool": "tool",
        END: "refiner"
    }
)

graph.add_edge("tool", "agent")
graph.add_edge("refiner", END)

app = graph.compile()


if __name__ == "__main__":
    user_input = input("Enter the query : ")

    result = app.invoke({
        "messages": [HumanMessage(content=user_input)]
    })

    # for msg in result["messages"]:
    #     print(msg.content)  
    print(result['messages'][-1].content)
