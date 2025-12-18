# --------------------------------------------------------------
# app.py – Streamlit UI for a LangChain Ollama agent with tools
# --------------------------------------------------------------
import streamlit as st
from langchain.agents import create_agent
from langchain_ollama.chat_models import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from tools import web_search, get_current_date,get_current_time
from helper import get_model_list

# ------------------------------------------------------------------
# Streamlit UI layout.
# ------------------------------------------------------------------
st.set_page_config(page_title="LangChain + Ollama Agent", page_icon="🤖")
st.subheader("LangChain Agent with Ollama (Streamlit UI) :sunglasses:")
# ------------------------------------------------------------------
# Model settings
# ------------------------------------------------------------------
try:
    with st.sidebar:
        st.subheader("Model settings")
        st.info("please select the model with tool support")
        model_list = get_model_list()
        if len(model_list) < 0:
            st.error("pull a model first. Eg, ollama pull llama3.2:3b")
        MODEL_NAME = st.selectbox(
            "Select any model", options=get_model_list(), placeholder="select model"
        )
        TEMPERATURE = float(st.text_input("Enter model temperature", value="0.0"))
        st.write(f"**Model:** `{MODEL_NAME}`")
        st.write(f"**Temperature:** `{TEMPERATURE}`")
        if st.button("🔄 Reset conversation"):
            st.session_state.clear()
except Exception as err:  # catch any exception that occurs during initialization
    st.error(f"Error: {err}")

# System prompt – you can edit this to suit your tone.
SYSTEM_PROMPT = (
    "You are a helpful assistant. If you don't know an answer, "
    "you will use the tools to get the answer. Use the tool properly to answer the user query."
    "check your answer before giving your answer" 
)

# Initialise the Ollama chat model.
try:
    llm = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)

    # Create the agent, binding the two tools we just defined.
    agent = create_agent(
        model=llm,
        tools=[web_search, get_current_date,get_current_time],
    )
except Exception as err:  # catch any exception that occurs during initialization
    st.error(f"Error: {err}")
# ------------------------------------------------------------------
# Session state handling.
# ------------------------------------------------------------------
# Store the full list of messages (SystemMessage + all user/assistant turns).
if "messages" not in st.session_state:
    st.session_state["messages"] = [SystemMessage(content=SYSTEM_PROMPT)]

for msg in st.session_state["messages"]:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").markdown(msg.content)
    elif isinstance(msg, AIMessage):
        st.chat_message("assistant").markdown(msg.content)


# ------------------------------------------------------------------
# Text input box for the user query.
# ------------------------------------------------------------------
user_input = st.chat_input("Ask anything…")
if user_input:
    # Append the new user message.
    st.session_state["messages"].append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)
    # ------------------------------------------------------------------
    # Run the agent in streaming mode.
    # ------------------------------------------------------------------
    # We collect the streamed chunks into a single string so we can
    # display them progressively.
    with st.chat_message("assistant"):
        full_response = ""
        tools = st.empty()
        placeholder = st.empty()
        placeholder.markdown(" **Generating response** ")
        # The `agent.stream` yields (chunk, metadata) tuples.
        for chunk, metadata in agent.stream(
            {"messages": st.session_state["messages"]},
            stream_mode="messages",
        ):
            # When the agent calls a tool, you can optionally log it.
            if metadata.get("langgraph_node") == "tools":
                # Show which tool was invoked (debug / transparency).
                tools.markdown(
                    f"*🔧 tool called:* **{getattr(chunk, 'name', '')}**"
                )
                continue
            # Normal text output from the LLM.
            if getattr(chunk, "content", ""):
                full_response += getattr(chunk, "content")
                placeholder.markdown(full_response)
        # Once streaming finishes, store the assistant reply.
        st.session_state["messages"].append(AIMessage(content=full_response))
