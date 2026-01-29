# --------------------------------------------------------------
# ui.py – Streamlit UI for a LangChain Ollama/Groq agent with tools
# --------------------------------------------------------------
import os
import streamlit as st
from langchain.agents import create_agent
from langchain_ollama.chat_models import ChatOllama
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from tools import web_search, get_current_date, get_current_time
from helper import get_model_list
from dotenv import load_dotenv
# ------------------------------------------------------------------
# Streamlit UI layout.
# ------------------------------------------------------------------
st.set_page_config(page_title="LangChain + Ollama/Groq Agent", page_icon="🤖")
st.subheader("LangChain Agent with Tools :sunglasses:")

load_dotenv()
# ------------------------------------------------------------------
# Model settings
# ------------------------------------------------------------------
try:
    with st.sidebar:
        # ------------------------------------------------------------------
        # Model settings section
        # ------------------------------------------------------------------
        st.subheader("Model settings")
        st.info("Please select a model provider and model with tool support")
        
        # Constants for configuration
        DEFAULT_TEMPERATURE = 0.0
        MIN_TEMPERATURE = 0.0
        MAX_TEMPERATURE = 2.0
        
        # Groq model list
        GROQ_MODELS = [
            "qwen/qwen3-32b",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b"
        ]
        
        # Initialize session state for model provider selection
        if "model_provider" not in st.session_state:
            st.session_state.model_provider = "Ollama"
        if "selected_model" not in st.session_state:
            st.session_state.selected_model = None
        if "selected_temperature" not in st.session_state:
            st.session_state.selected_temperature = DEFAULT_TEMPERATURE
        if "groq_api_key" not in st.session_state:
            st.session_state.groq_api_key = ""
        
        # Model provider selection
        model_provider = st.radio(
            label="Select Model Provider",
            options=["Ollama", "Groq"],
            index=0 if st.session_state.model_provider == "Ollama" else 1,
            key="provider_selector",
            help="Choose between local Ollama or cloud-based Groq"
        )
        st.session_state.model_provider = model_provider
        
        # Cache model list to avoid redundant API calls
        @st.cache_data(ttl=300)  # Cache for 5 minutes
        def get_cached_model_list():
            """Get and cache the list of available Ollama models."""
            try:
                return get_model_list()
            except Exception as e:
                st.error(f"Failed to fetch model list: {e}")
                return []
        
        # Handle Ollama provider
        if model_provider == "Ollama":
            # Fetch model list once
            model_list = get_cached_model_list()
            
            # Handle empty model list case
            if not model_list:
                st.error(
                    "No models found. Please pull a model first. "
                    "Example: `ollama pull llama3.2:3b`"
                )
                st.stop()
            
            # Initialize default model if not set
            if st.session_state.selected_model is None or st.session_state.selected_model not in model_list:
                st.session_state.selected_model = model_list[0]
            
            # Model selection with key for proper state management
            MODEL_NAME = st.selectbox(
                label="Select a model",
                options=model_list,
                index=model_list.index(st.session_state.selected_model),
                key="ollama_model_selector",
                help="Choose an Ollama model that supports tool calling"
            )
            st.session_state.selected_model = MODEL_NAME
            GROQ_API_KEY = None
        
        # Handle Groq provider
        else:
            # Try to get API key from environment variable
            env_api_key = os.getenv("GROQ_API_KEY")
            
            # Use environment key if available, otherwise use session state or prompt user
            if env_api_key:
                GROQ_API_KEY = env_api_key
                st.success("✅ Groq API key loaded from environment variable")
            else:
                # Show API key input if not in environment
                GROQ_API_KEY = st.text_input(
                    label="Enter Groq API Key",
                    type="password",
                    value=st.session_state.groq_api_key,
                    key="groq_api_key_input",
                    help="Get your API key from https://console.groq.com/keys"
                )
                st.session_state.groq_api_key = GROQ_API_KEY
                
                if not GROQ_API_KEY:
                    st.warning("⚠️ Please enter your Groq API key to continue")
                    st.info("💡 Tip: Set GROQ_API_KEY environment variable to avoid entering it every time")
            
            # Initialize default model if not set
            if st.session_state.selected_model is None or st.session_state.selected_model not in GROQ_MODELS:
                st.session_state.selected_model = GROQ_MODELS[0]
            
            # Model selection for Groq
            MODEL_NAME = st.selectbox(
                label="Select a model",
                options=GROQ_MODELS,
                index=GROQ_MODELS.index(st.session_state.selected_model),
                key="groq_model_selector",
                help="Choose a Groq model that supports tool calling"
            )
            st.session_state.selected_model = MODEL_NAME
        
        # Temperature input with validation using number_input instead of text_input
        TEMPERATURE = st.number_input(
            label="Model temperature",
            min_value=MIN_TEMPERATURE,
            max_value=MAX_TEMPERATURE,
            value=st.session_state.selected_temperature,
            step=0.1,
            format="%.1f",
            key="temperature_input",
            help="Controls randomness: 0.0 = deterministic, 2.0 = very creative"
        )
        st.session_state.selected_temperature = TEMPERATURE
        
        # Display current settings
        st.markdown(f"**Provider:** `{model_provider}`")
        st.markdown(f"**Model:** `{MODEL_NAME}`")
        st.markdown(f"**Temperature:** `{TEMPERATURE:.1f}`")
        
        # Reset conversation button with confirmation
        if st.button("🔄 Reset conversation", key="reset_conversation"):
            st.session_state.clear()
            # Reinitialize session state after clear
            st.session_state.model_provider = model_provider
            st.session_state.selected_model = MODEL_NAME
            st.session_state.selected_temperature = TEMPERATURE
            st.session_state.groq_api_key = GROQ_API_KEY if model_provider == "Groq" else ""
            st.success("Conversation reset successfully!")
            st.rerun()
except Exception as err:  # catch any exception that occurs during initialization
    st.error(f"Error: {err}")

# System prompt – optimized for effective tool usage
SYSTEM_PROMPT = """You are a helpful AI assistant with access to powerful tools that enhance your capabilities.

## Available Tools:
1. **web_search**: Search the internet for current information, facts, news, and real-time data
2. **get_current_date**: Get today's date in a formatted string
3. **get_current_time**: Get the current time in a formatted string

## Tool Usage Guidelines:
- **Use web_search when**: The user asks about current events, recent information, facts you're unsure about, or anything that requires up-to-date knowledge
- **Use get_current_date when**: The user asks about today's date, needs date information, or references "today"
- **Use get_current_time when**: The user asks about the current time or needs time-related information
- **Think before acting**: Analyze the user's query to determine which tool(s) are needed
- **Use tools proactively**: Don't wait for the user to explicitly ask for a tool - use them when they would help provide a better answer
- **Combine tools when needed**: Some queries may require multiple tools (e.g., searching for today's news)

## Response Guidelines:
- give reference link for the article retrive from the web search tool
- Always verify your answers using tools when accuracy is important
- Provide clear, well-structured responses
- If a tool fails or returns unexpected results, explain the issue and try an alternative approach
- Be transparent about when you're using tools and what information you're retrieving
- After using tools, synthesize the information into a helpful, natural response

## Your Goal:
Provide accurate, helpful, and timely responses by leveraging your tools effectively. When in doubt, use the appropriate tool to gather the information needed to give the best possible answer."""

# Initialise the chat model based on provider selection.
try:
    # Get the model provider from session state
    provider = st.session_state.get("model_provider", "Ollama")
    
    # Initialize the appropriate LLM based on provider
    if provider == "Ollama":
        llm = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)
    elif provider == "Groq":
        # Validate API key for Groq
        api_key = st.session_state.get("groq_api_key") or os.getenv("GROQ_API_KEY")
        if not api_key:
            st.error("Groq API key is required. Please enter it in the sidebar.")
            st.stop()
        
        llm = ChatGroq(
            model_name=MODEL_NAME,
            temperature=TEMPERATURE,
            api_key=api_key
        )
    else:
        st.error(f"Unknown provider: {provider}")
        st.stop()

    # Create the agent, binding the tools we just defined.
    agent = create_agent(
        model=llm,
        tools=[web_search, get_current_date, get_current_time],
    )
except Exception as err:  # catch any exception that occurs during initialization
    st.error(f"Error initializing model: {err}")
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
