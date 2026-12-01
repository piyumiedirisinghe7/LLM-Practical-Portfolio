import ctypes
import datetime
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pyautogui
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from agent_calc import calculator  # tool from Part A


@tool
def get_datetime() -> str:
    """Get the current date and time."""
    return datetime.datetime.now().strftime("%A, %d %B %Y, %H:%M:%S")


@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text in it."""
    subprocess.Popen("notepad.exe")
    time.sleep(2)
    pyautogui.hotkey("ctrl", "n")  # new empty tab so we never type into an old file
    time.sleep(1)
    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: {text}"


@tool
def find_files(directory: str, pattern: str) -> str:
    """Search a directory (and its subfolders) for files by name or extension.
    Examples of pattern: '*.pdf' or 'report*'."""
    folder = Path(directory)
    if not folder.exists():
        return f"Directory not found: {directory}"
    matches = [str(f) for f in folder.rglob(pattern)][:20]
    return "\n".join(matches) if matches else "No files found."


@tool
def create_text_file(path: str, content: str) -> str:
    """Create a text file at the given full path with the given content."""
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")
    return f"Created {file} with content: {content}"


class _MemStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@tool
def system_info() -> str:
    """Get the operating system, processor and memory information of this computer."""
    mem = _MemStatus()
    mem.dwLength = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    return (
        f"OS: {platform.platform()}\n"
        f"Processor: {platform.processor()}\n"
        f"CPU cores: {os.cpu_count()}\n"
        f"Total RAM: {mem.ullTotalPhys / 1024**3:.1f} GB"
    )


tools = [calculator, get_datetime, open_notepad, find_files, create_text_file, system_info]
tool_map = {t.name: t for t in tools}
llm_with_tools = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

SYSTEM = SystemMessage(
    "You are a helpful assistant that controls a Windows computer with tools. "
    "Use a tool whenever the request needs one, and use the exact paths the user gives. "
    "After the tool result, answer briefly."
)


def run_agent(query):
    messages = [SYSTEM, HumanMessage(query)]
    for _ in range(5):
        ai = llm_with_tools.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.content
        for call in ai.tool_calls:
            print("Tool call:", call["name"], call["args"])
            try:
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Tool error: {e}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return "Stopped: too many steps."


TEST_QUERIES = [
    "Calculate 25 x 4",
    "What is the date today?",
    "Open Notepad and write Hello Students",
    r"Find all PDF files in C:\Users\piyum\Downloads",
    r"Create a file called test.txt in C:\Users\piyum\Documents\agent_test with Hello World",
    "Show my computer specifications",
]

if __name__ == "__main__":
    if "--test" in sys.argv:
        for q in TEST_QUERIES:
            print("\nYou:", q)
            print("Agent:", run_agent(q))
            time.sleep(3)
    else:
        while True:
            q = input("\nYou (type 'exit' to quit): ")
            if q.strip().lower() == "exit":
                break
            print("Agent:", run_agent(q))