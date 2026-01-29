
from langchain.agents import create_agent
from langchain_ollama.chat_models import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from langchain_experimental.utilities import PythonREPL
from tools import web_search,get_current_date,get_current_time
console = Console()
python_repl = PythonREPL()
MODEL_NAME = "llama3.2:3b"  # change to the model you have locally
# list of tools to bind
tools=[web_search,get_current_date,get_current_time,python_repl.run]
messages = {
    "messages": [
        SystemMessage(
            "You are a helpful assistant. you will understand the user prompt give a simple and clear answer" \
            "always remember you have access to different tools" \
            "use the tool to get the proper data to response" \
            "you have the access to current date tool to get the today date"
        )
    ]
}

try:
    llm = ChatOllama(model=MODEL_NAME)

    agent = create_agent(
        model=llm,
        tools=tools
    )
except Exception as err:
    console.print_exception(err)

with console.screen(style="bold white on red") as screen:
    while True:
        full_response = ""
        user_query = screen.console.input("Ask any question:(press q to exit) ")
        if user_query == "q":
            break
        messages["messages"].append(HumanMessage(user_query))
        with Live(
            console=console,
            screen=True,
            refresh_per_second=10,
            vertical_overflow="visible",
        ) as live:
            try:
                for chunk, metadata in agent.stream(
                    messages,
                    stream_mode="messages",
                ):
                    # print(metadata['langgraph_node'])
                    if metadata["langgraph_node"] == "tools":
                        live.update(
                            Markdown("\n\n**tool called:** \n" + getattr(chunk, "name"))
                        )
                    elif getattr(chunk, "content") != "":
                        full_response += getattr(chunk, "content")
                        live.update(Markdown(full_response))
                messages["messages"].append(AIMessage(full_response))
            except Exception as err:
                console.print_exception(err)
        screen.console.print(
            "\n[bold green]full response:[/bold green]\n", Markdown(full_response), "\n"
        )
