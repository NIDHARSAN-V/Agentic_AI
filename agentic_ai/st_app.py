import streamlit as st

from langchain_core.messages import HumanMessage
from app import app   # <-- import your compiled graph here

# ---------------- UI CONFIG ----------------
st.set_page_config(
    page_title="Stock AI Agent",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Stock AI Agent (LangGraph + Groq)")

st.markdown("Ask anything about stocks like price, news, fundamentals, etc.")

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- INPUT ----------------
query = st.text_input("Enter your stock query:", placeholder="e.g. GOOGL current price and news")

col1, col2 = st.columns([1, 1])

with col1:
    run = st.button("🚀 Run Agent")

with col2:
    clear = st.button("🧹 Clear Chat")

if clear:
    st.session_state.history = []

# ---------------- RUN AGENT ----------------
if run and query:

    with st.spinner("Thinking... 🤖"):

        result = app.invoke({
            "messages": [HumanMessage(content=query)],
            "symbol": ""
        })

        final_answer = result["messages"][-1].content

        st.session_state.history.append((query, final_answer))

# ---------------- DISPLAY CHAT HISTORY ----------------
st.markdown("---")
st.subheader("📜 Conversation")

for q, a in reversed(st.session_state.history):

    with st.container():
        st.markdown(f"### 🧑 You")
        st.write(q)

        st.markdown(f"### 🤖 Agent")
        st.success(a)

        st.markdown("---")