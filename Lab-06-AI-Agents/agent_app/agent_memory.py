import sqlite3
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from agent_calc import calculator  # Calculator tool from Part A

DB_FILE = "agent_memory.db"


def get_conn():
    conn = sqlite3.connect(DB_FILE)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS memory ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, content TEXT)"
    )
    return conn


def save_memory(text):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO memory (created_at, content) VALUES (?, ?)",
            (datetime.now().isoformat(timespec="seconds"), text),
        )


@tool
def memory_search(keyword: str) -> str:
    """Search information the user told me earlier (name, preferences, facts).
    Use ONE short keyword, for example: name, food, city."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT content FROM memory WHERE content LIKE ? ORDER BY id DESC LIMIT 5",
            (f"%{keyword}%",),
        ).fetchall()
    if not rows:
        return "No stored information found."
    return "The user previously said:\n" + "\n".join(f"- {r[0]}" for r in rows)

tools = [calculator, memory_search]
tool_map = {t.name: t for t in tools}
llm_with_tools = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

SYSTEM = SystemMessage(
    "You are a helpful assistant with two tools: calculator and memory_search. "
    "When the user asks about themselves (their name, preferences or facts they "
    "told you before), you MUST call memory_search with one short keyword before "
    "answering. If the user just tells you something, reply politely and briefly. "
    "The stored text was written by the USER, so answer in the second person "
    "(for example: 'Your name is ...'). Only call memory_search when the user asks "
    "a question about themselves."
)


def run_agent(query):
    # statements are stored in memory; questions are not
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