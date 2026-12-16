from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    timeout=20,
    max_retries=1,
)

search = TavilySearch(max_results=2)

tools = [search]

model_with_tools = model.bind_tools(tools)

if __name__ == "__main__":
    response = model_with_tools.invoke([HumanMessage(content="What is the current weather in istanbul now?")])
    print(response.content)
    print(response.tool_calls)