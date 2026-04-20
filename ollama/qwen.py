import streamlit as st
from langchain_community.llms import Ollama
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

# Initialize LLM
llm = Ollama(model="qwen3:1.7b")

# -----------------------------
# 🧠 Define State (Memory + Data)
# -----------------------------
class AgentState(TypedDict):
    input: str
    plan: str
    response: str
    review: str
    history: List[str]


# -----------------------------
# 🤖 Agent 1: Planner
# -----------------------------
def planner_agent(state: AgentState):
    prompt = f"""
    You are a planner agent.
    Understand the user's request and create a plan.

    User Input: {state['input']}
    """
    plan = llm.invoke(prompt)

    return {
        "plan": plan,
        "history": state["history"] + [f"Plan: {plan}"]
    }


# -----------------------------
# ⚙️ Agent 2: Executor
# -----------------------------
def executor_agent(state: AgentState):
    prompt = f"""
    You are an executor agent.
    Follow this plan and generate response.

    Plan: {state['plan']}
    """
    response = llm.invoke(prompt)

    return {
        "response": response,
        "history": state["history"] + [f"Response: {response}"]
    }


# -----------------------------
# 🔍 Agent 3: Reviewer
# -----------------------------
def reviewer_agent(state: AgentState):
    prompt = f"""
    You are a reviewer agent.
    Improve the response if needed.

    Response: {state['response']}
    """
    review = llm.invoke(prompt)

    return {
        "review": review,
        "history": state["history"] + [f"Review: {review}"]
    }


# -----------------------------
# 🔗 Build LangGraph
# -----------------------------
graph = StateGraph(AgentState)

graph.add_node("planner", planner_agent)
graph.add_node("executor", executor_agent)
graph.add_node("reviewer", reviewer_agent)

graph.set_entry_point("planner")

graph.add_edge("planner", "executor")
graph.add_edge("executor", "reviewer")
graph.add_edge("reviewer", END)

app_graph = graph.compile()


# -----------------------------
# 🎯 Streamlit UI
# -----------------------------
st.set_page_config(page_title="LangGraph Multi-Agent Chat")
st.title("🤖 LangGraph Multi-Agent System")

# Session memory
if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("Enter your prompt:")

if st.button("Generate Response"):
    if user_input:
        with st.spinner("Agents are thinking..."):

            result = app_graph.invoke({
                "input": user_input,
                "plan": "",
                "response": "",
                "review": "",
                "history": st.session_state.history
            })

            st.session_state.history = result["history"]

        st.success("Final Output:")
        st.write(result["review"])

        st.subheader("🧠 Memory (State History)")
        for item in st.session_state.history:
            st.write(item)

    else:
        st.warning("Please enter a prompt.")