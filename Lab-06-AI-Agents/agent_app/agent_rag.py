from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings

from agent_calc import calculator
from agent_memory import memory_search, save_memory

# Lab 5 vector store (built by Lab-05-RAG-Pipeline/rag_app/ingest.py)
RAG_DB = Path(__file__).resolve().parents[2] / "Lab-05-RAG-Pipeline" / "rag_app" / "chroma_db"
vectorstore = Chroma(
    persist_directory=str(RAG_DB),
    embedding_function=OllamaEmbeddings(model="qwen3-embedding:0.6b"),
    collection_name="university_docs",
)


@tool
def rag_search(question: str) -> str:
    """Search the university knowledge base (PUSL3205 lecture slides and lab sheets)
    and return the most relevant passages with their source file and page."""
    docs = vectorstore.similarity_search(question, k=4)
    if not docs:
        return "No relevant passages found."
    return "\n\n".join(
        f"[{d.metadata['source']}, page {d.metadata['page'] + 1}]\n{d.page_content}"
        for d in docs
    )


tools = [calculator, memory_search, rag_search]
tool_map = {t.name: t for t in tools}
llm_with_tools = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

SYSTEM = SystemMessage(
    "You are a university assistant with three tools: calculator, memory_search "
    "and rag_search. Use rag_search for questions about the course content, and "
    "answer only from the passages it returns, mentioning the source file. "
    "If the passages do not contain the answer, say that you could not find it. "
    "Use memory_search only when the user asks about themselves (for example "
    "their name) and answer in the second person. Use calculator for arithmetic."
)


def run_agent(query):
    if not query.strip().endswith("?"):
        save_memory(query.strip())
    messages = [SYSTEM, HumanMessage(query)]
    for _ in range(5):
        ai = llm_with_tools.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content
        for call in ai.tool_calls:
            print("Tool call:", call["name"], call["args"])
            result = tool_map[call["name"]].invoke(call["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return "Stopped: too many steps."


if __name__ == "__main__":
    while True:
        q = input("\nYou (type 'exit' to quit): ")
        if q.strip().lower() == "exit":
            break
        print("Agent:", run_agent(q))