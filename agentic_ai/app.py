from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
import operator
from langchain_core.prompts import ChatPromptTemplate

from tools.stock_price_tool import get_stock_price
from tools.hist_data_tool import get_historical_data
from tools.fundamental_tool import get_fundamentals
from tools.stock_cmp_tool import compare_stocks
from tools.news_tool import get_stock_news
from tools.chart_vis_tool import plot_stock_price
from tools.indian_stock_supp_tool import get_indian_stock_price


# ---------------- STATE ----------------
class AgentState(TypedDict):
    symbol: str
    messages: Annotated[list, operator.add]




# ---------------- LLM ----------------
llm = ChatGroq(
    groq_api_key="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",   
    model="llama-3.1-8b-instant"
)


# ---------------- TOOLS ----------------
tools = [
    get_stock_price,
    get_historical_data,
    get_fundamentals,
    compare_stocks,
    get_stock_news,
    plot_stock_price,
    get_indian_stock_price
]

llm_with_tools = llm.bind_tools(tools, tool_choice="auto")


tool_map = {
    "get_stock_price": get_stock_price,
    "get_historical_data": get_historical_data,
    "get_fundamentals": get_fundamentals,
    "compare_stocks": compare_stocks,
    "get_stock_news": get_stock_news,
    "plot_stock_price": plot_stock_price,
    "get_indian_stock_price": get_indian_stock_price
}


# ---------------- SYMBOL EXTRACTOR ----------------
symbol_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Extract ONLY stock symbol or company name. Return only one value like AAPL, INFY, RELIANCE."),
    ("human", "{query}")
])


def symbol_extractor_node(state: AgentState):
    user_query = state["messages"][0].content

    response = llm.invoke(symbol_prompt.invoke({"query": user_query}))
    symbol = response.content.strip().upper()
    
    return {
        "symbol": symbol,
        "messages": state["messages"]
    }


# ---------------- AGENT NODE ----------------
def agent_node(state: AgentState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ---------------- TOOL NODE (FIXED) ----------------
def tool_node(state: AgentState):
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls

    results = []

    for call in tool_calls:
        tool_name = call["name"]
        tool_args = dict(call["args"])

        tool = tool_map.get(tool_name)
        if not tool:
            continue

        result = tool.invoke(tool_args)

        # ✅ FIX: Use ToolMessage instead of AIMessage
        results.append(
            ToolMessage(
                content=str(result),
                tool_call_id=call["id"]
            )
        )

    return {"messages": results}


# ---------------- REFINE PROMPT ----------------
refine_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a financial assistant. "
     "Convert raw stock data into a clear, professional response.\n\n"

     "STRICT OUTPUT FORMAT:\n"
     "1. Always present data in a TABLE format when possible.\n"
     "2. Then add a short insight section.\n"
     "3. Do NOT hallucinate or add external data.\n\n"

     "After the table, add:\n"
     "-Insight (1-3 bullet points)\n"
    ),

    ("human", "User query: {query}"),
    ("human", "Raw response: {response}")
])

# ---------------- REFINE NODE ----------------
def refine_node(state: AgentState):
    messages = state["messages"]

    user_query = messages[0].content

   
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    last_response = tool_messages[-1].content if tool_messages else ""

    prompt = refine_prompt.invoke({
        "query": user_query,
        "response": last_response
    })

    refined = llm.invoke(prompt)

    return {
        "messages": [AIMessage(content=refined.content)]
    }


# ---------------- ROUTER ----------------
def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        return "tool"

    return "refine"







# ---------------- GRAPH ----------------
graph = StateGraph(AgentState)

graph.add_node("symbol_extractor", symbol_extractor_node)
graph.add_node("agent", agent_node)
graph.add_node("tool", tool_node)
graph.add_node("refiner", refine_node)



graph.set_entry_point("symbol_extractor")

graph.add_edge("symbol_extractor", "agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tool": "tool",
        "refine": "refiner"
    }
)

graph.add_edge("tool", "agent")
graph.add_edge("refiner", END)

app = graph.compile()



if __name__ == "__main__":
    user_input = input("Enter query: ")

    result = app.invoke({
        "messages": [HumanMessage(content=user_input)],
        "symbol": ""
    })
    print(result['messages'])
    print("========================================================================")
    print("\nFINAL ANSWER:\n")
    print(result["messages"][-1].content)