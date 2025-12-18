# LangChain Agent with web search tool

AI Agent using LangChain with web search tool. A lightweight, end‑to‑end chatbot built with LangChain, Ollama, and Streamlit.
The app streams responses from an Ollama model, keeps conversation history, and lets you add custom tools (e.g., web search, date‑time).

## Features

- **Ollama model integration** – Connect to any locally‑served Ollama model via LangChain.

- **Streaming responses** – Partial replies appear instantly in the Streamlit UI, creating a smooth chat experience.

- **Persistent chat history** – All messages (system prompt, user, assistant) are stored in st.session_state, so context is retained across turns.

- **Tool support** – Example tools (web_search, get_current_date_time) are bound to the agent; you can add your own.
- **Simple UI** – Streamlit handles the chat layout, message bubbles, and sidebar configuration.

## Screenshots
![Chatbot in Action](https://raw.githubusercontent.com/Mangaleshwaran2002/Chatbot-using-LangChain-Ollama-and-Streamlit/refs/heads/master/screenshots/Screencast_recording.gif)

## Requirements

To run this application, you'll need to install the following Python packages:

* Python ≥ 3.8
* LangChain
* Ollama installed and running locally (ollama serve)
* Streamlit

## Setup

Step 1: **Clone the Repository**

```bash
git clone https://github.com/Mangaleshwaran2002/Chatbot-using-LangChain-Ollama-and-Streamlit.git
cd Chatbot-using-LangChain-Ollama-and-Streamlit
```

Step 2: **Create a virtual environment (recommended)**

```bash
uv init
(or)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.\.venv\Scripts\activate    # Windows
```

Step 3: **Install dependencies**

```bash
pip install -r requirements.txt
(or)
uv pip install -r requirements.txt
```

Step 4: **Ensure Ollama is running**

```bash
ollama serve  # Run in a separate terminal
```

### **Running the Application**

Step 5:  **Streamlit UI (app.py)**

```bash
streamlit run app.py
# or, with uv:
uv run streamlit run app.py
```

- The sidebar lets you pick a model from the locally‑available list and set the temperature.

- Click 🔄 Reset conversation to clear the chat history.

**Console version (main.py)**

```bash
python main.py
# or, with uv:
uv run main.py
``` 
- Interact via the terminal.
- Press q to quit.


## Contributing
Contributions are welcome! Follow these steps:

1. Fork the repo and create a feature branch.
2. Write tests (if adding new logic) and ensure existing ones pass.
3. Keep the code style consistent with black / flake8.
4. Submit a Pull Request with a clear description of the change.
5. Please open an issue first if you’re planning a large modification.

## License
This project is licensed under the MIT License - see the LICENSE file for details.