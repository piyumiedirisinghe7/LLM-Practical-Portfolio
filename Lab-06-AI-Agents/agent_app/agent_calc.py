import re
import subprocess
import time

import pyautogui
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

pyautogui.FAILSAFE = True  # move the mouse to a screen corner to stop


@tool
def calculator(expression: str) -> str:
    """Open the Windows Calculator, type an arithmetic expression and return
    the result. Use * for multiplication and / for division. Example: 25*4"""
    expression = expression.replace("x", "*").replace("×", "*").replace(" ", "")
    if not re.fullmatch(r"[0-9+\-*/().]+", expression):
        return "Error: only numbers and + - * / ( ) are allowed."
    result = eval(expression)  # safe: input is restricted by the regex above
    subprocess.Popen("calc.exe")
    time.sleep(2)
    pyautogui.write(expression, interval=0.15)
    pyautogui.press("enter")
    return f"{expression} = {result}"


llm = ChatOllama(model="llama3.2:3b", temperature=0)
tools = [calculator]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


def run_agent(query):
    messages = [HumanMessage(query)]
    for _ in range(5):  # agent loop with a step limit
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