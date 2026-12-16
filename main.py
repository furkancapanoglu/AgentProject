from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langsmith import Client

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    timeout=20,
    max_retries=1,
)

conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
memory = SqliteSaver(conn)


search = TavilySearch(max_results=2)

client = Client()
prompt = client.pull_prompt("hwchase17/react")

tools = [search]



agent_executor = create_react_agent(model, tools, checkpointer=memory)

config = {"configurable" : {"thread_id" : "abc123"}}

if __name__ == "__main__":
    while True:
        user_input = input("> ")
        if user_input.lower() in ("q", "exit"):
            break
        for chunk in agent_executor.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
        ):
            print(chunk)
            print("--")