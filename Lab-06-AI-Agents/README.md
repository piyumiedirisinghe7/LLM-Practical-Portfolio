# Lab 6 - Building a Tool-Using AI Agent with Ollama

## Laboratory Session
Lab 6 - Tool-Using AI Agents. Completed on 1 December 2026 (local laptop, Windows 11, Ollama `llama3.2:3b`, no GPU).

## Objective
To build AI agents that use tools: the LLM decides which tool to call, the tool runs, and the result is returned to the LLM to produce the final answer. The lab covers a calculator agent (Part A), more tools (exercise), SQLite memory (Part B) and a RAG tool (Part C).

## Tasks and Implementation
Code: [`agent_app/`](agent_app/). Libraries: `langchain-core`, `langchain-ollama`, `langchain-chroma`, `pyautogui`, `pygetwindow`, `sqlite3`.

1. **Part A - `agent_calc.py`:** a `calculator` tool (LangChain `@tool`) opens the Windows Calculator with `pyautogui` and types the expression. The tool is registered with the model using `bind_tools`. An agent loop (up to 5 steps) calls the model, runs the requested tool and sends the tool result back until the model gives a final answer.
2. **Exercise - `agent_tools.py`:** six tools (calculator, date and time, Notepad, file search, file creation, system information), tested with the six queries from the lab sheet (`python agent_tools.py --test`).
3. **Part B - `agent_memory.py`:** an SQLite database (`agent_memory.db`) stores the statements the user makes, and a `memory_search` tool looks up the stored text by keyword (`LIKE`). Statements are stored, questions are not.
4. **Part C - `agent_rag.py`:** a `rag_search` tool searches the Chroma vector store built in Lab 5 and returns the top 4 passages with their source and page. The agent has three tools: calculator, memory search and RAG search.
5. **Not attempted:** Part D (Google Calendar tools) and Part E (n8n with Docker), because of time. ✏️ CONFIRM this is true for you (or write what you did), then delete this marker.
6. **Paths:** the lab sheet uses `D:\MSC AI`, which does not exist on my laptop, so I used my Downloads folder and `Documents\agent_test` instead.

## Results and Evidence
![Calculator agent](screenshots/01-calculator-agent.png)
![Six test queries (1-4)](screenshots/02-multi-tool-tests.png)
![Six test queries (4-6)](screenshots/02b-multi-tool-tests.png)
![Notepad tool](screenshots/03-notepad.png)
![Created file](screenshots/04-created-file.png)
![Memory conversation](screenshots/05-memory-conversation.png)
![Memory after restart](screenshots/06-memory-after-restart.png)
![RAG agent](screenshots/07-rag-agent.png)

- **Part A:** "Calculate 25 x 4" called `calculator {'expression': '25*4'}`, the Calculator opened and showed 100, and the agent answered "The result of 25*4 is 100."
- **Exercise (6 queries):** each query called the expected tool: calculator (100), `get_datetime` (Tuesday, December 1, 2026), `open_notepad` ("Hello Students"), `find_files` (PDF files in Downloads, 20 listed), `create_text_file` (`test.txt` with "Hello World", 11 bytes, checked in File Explorer) and `system_info` (Windows 11, 12 CPU cores, 15.7 GB RAM).
- **Part B (before the fix):** "What is my name?" called `memory_search {'keyword': 'name'}` correctly, but the agent answered "I'm Piyumi", because the stored text "My name is Piyumi" was passed back without saying that the user wrote it. For the statement "I like pizza" it also called `memory_search` with the keyword "food", which was not needed.
- **Part B (after the fix):** I made the tool return "The user previously said: ..." and added a rule to the system prompt that stored text is written by the user and must be answered in the second person. The agent then answered "Your name is Piyumi." After closing and restarting the program it still answered correctly, because the data is stored in SQLite.
- **Part C:** "What is the purpose of a vector database in RAG?" and "How do I check that the Ollama service is running?" called `rag_search` and answered from the course material (`http://localhost:11434`). "Calculate 12*7" called `calculator` (84). "What is my name?" called `memory_search` ("You said 'My name is Piyumi'"). The out-of-scope question (2022 football world cup) called `rag_search` and the agent said "I could not find the answer in the passages."

## Observations
- **Tool choice:** The agent usually chose the right tool (calculator for arithmetic, Notepad for writing text, `rag_search` for course questions). It sometimes called a tool that was not needed: for the statement "I like pizza" it called `memory_search` with the keyword "food".
- **"I'm Piyumi" fix:** The agent first answered "I'm Piyumi" because the stored text "My name is Piyumi" was passed back without saying that the user had written it. I fixed it by changing the tool's return message to "The user previously said: ..." and by adding a rule to the system prompt that stored text is written by the user.
- **Following instructions:** In Part C the system prompt told the agent to mention the source file, but the 3B model did not do it. Small models often ignore longer instructions and just give a direct answer.
- **Memory wording:** The memory answer was "You said 'My name is Piyumi'" instead of "Your name is Piyumi". The information was correct, but the wording was different.
- **Problem I hit:** the first Notepad test typed "Hello Students" into an old Notepad tab that Windows had restored. I fixed it by adding `Ctrl+N` (a new empty tab) before typing. I also fixed an `IndentationError` caused by my own edit.
- The calculator and Notepad tools use `pyautogui`, so they only work while the screen is free (the mouse and keyboard must not be touched).

## Learning Outcomes
- I learned what an agent loop is: the LLM decides which tool to call, the tool is run, and the LLM uses the result to answer.
- I learned how to use `bind_tools` to give the LLM access to tools such as the calculator, Notepad and memory search.
- I learned how memory (SQLite) and RAG (Chroma) can be added as tools to make an agent more useful.

## AI Use Declaration (this lab)
I used Claude to explain the agent and tool-calling ideas, to give me the code for `agent_calc.py`, `agent_tools.py`, `agent_memory.py` and `agent_rag.py` (I pasted and ran it myself), to help with debugging, and to check and format this README. ✏️ CONFIRM: if you used another AI tool (for example Gemini or DeepSeek) for any code or wording in this lab, add one sentence saying so, then delete this marker. I ran all the tests and took all the screenshots myself.