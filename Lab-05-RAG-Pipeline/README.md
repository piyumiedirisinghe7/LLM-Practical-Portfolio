# Lab 5 - Retrieval-Augmented Generation (RAG) Pipeline

## Laboratory Session
Lab 5 - RAG Architecture. Completed on 1 December 2026 (local laptop, Ollama, no GPU).

## Objective
To build a local RAG application that answers questions from PDF documents: load the PDFs, split them into chunks, embed them, store them in a vector database, retrieve the most relevant chunks and let an LLM answer using only that context, with a Streamlit chat interface.

## Tasks and Implementation
Code: [`rag_app/`](rag_app/)

1. **Documents:** 12 PDFs of the PUSL3205 module (Weeks 1-6 and Lab sheets 1-6), 208 pages in total.
2. **`ingest.py`:** loads the PDFs with PyMuPDFLoader, splits them with RecursiveCharacterTextSplitter (chunk size 1000, overlap 200) into 205 chunks, embeds them with `qwen3-embedding:0.6b` (Ollama) and stores them in a persistent ChromaDB collection (`chroma_db`).
3. **`rag_pipeline.py`:** retrieves the top k chunks by similarity, puts them in a prompt and asks `llama3.2:3b` (Ollama, temperature 0) to answer only from the context. It returns the answer together with the source file names and page numbers.
4. **`app.py`:** a Streamlit chat interface with chat history, a "Sources" expander under each answer and a sidebar to upload extra PDFs into the knowledge base.
5. **Environment:** the lab sheet suggests a virtual environment. The `rag_env` activation did not work on my laptop, so I installed the packages into my global Python 3.13. `requirements.txt` is therefore a short list written by hand, not a `pip freeze`.

Run: `python ingest.py` once, then `streamlit run app.py`.

## Results and Evidence
![Ingestion](screenshots/01-ingest.png)
![Test before the prompt change](screenshots/02-pipeline-test-before.png)
![Test after the prompt change](screenshots/03-pipeline-test-after.png)
![Streamlit chat](screenshots/04-streamlit-chat.png)
![PDF upload](screenshots/05-upload.png)
![False refusal](screenshots/06-false-refusal.png)

**Ingestion:** 208 pages became 205 chunks and the vector store was saved.

**First version (k = 4, short prompt):**
- "What is LoRA and why is it used?" returned that LoRA stands for "Layered Attention Mechanism", which is wrong (it is Low-Rank Adaptation). The retrieved Week 4 pages (29-30) did not contain a definition of LoRA, and the model used its own (wrong) knowledge.
- "What does the lab sheet ask me to do in Lab 5?" returned "I could not find this", although Lab_sheet_5 page 4 was retrieved.
- "Who won the 2022 football world cup?" correctly returned "I could not find this in the course materials."

**Second version (k = 6, prompt with rules: no outside knowledge, do not expand acronyms, fixed fallback sentence):**
- "Which command installs the Python libraries for the RAG lab?": returned the `pip install langchain ...` command from the lab sheet, with Lab_sheet_5 as the source.
- "What is the purpose of a vector database in RAG?": returned a short correct description (Week 5 and Lab sheet pages).
- "How do I check that the Ollama service is running?" (Streamlit app): returned `http://localhost:11434` from the lab sheet.
- "Who won the 2022 football world cup?": "I could not find this in the course materials."
- "What is the difference between LoRA and QLoRA?": "I could not find this in the course materials." Week 4 page 34 (which says quantization reduces the memory of the pretrained model and LoRA reduces the number of parameters to train) was among the retrieved pages (32-34), so the retriever worked but the model still refused. This is a false "not found" caused by the strict prompt and the small 3B model.

**PDF upload:** I uploaded a PDF from another module (PUSL2100 "Implementing a Genetic Algorithm" slides) with the sidebar and asked "How is a genotype represented for the N-Queens problem?". The answer ("An Integer Array [c_1, c_2, ..., c_N]") came only from the uploaded file (Sources: pages 2-7 of that PDF), so the upload works. The answer was short and did not mention that the index is the row and the value is the column.

## Observations
- In the first version, the retrieved Week 4 pages (29-30) did not contain a definition of LoRA, so the model used its own knowledge and gave a wrong answer ("Layered Attention Mechanism").
- In the second version, the rules in the prompt made the model say "I could not find this" instead of guessing when the context did not clearly contain the answer.
- The LoRA vs QLoRA question still failed even though the right page (Week 4, page 34) was retrieved. The strict prompt removed the wrong answer but made the model over-cautious, so there is a trade-off between hallucination and false refusals.
- The "Sources" expander is useful because I can check whether an answer really came from the documents.
- On my CPU an answer took roughly 30-60 seconds (my estimate, not exactly timed).
- The slide PDFs contain little text (many slides are mainly images), so some questions cannot be answered from the extracted text.
- Compared with Lab 4: the fine-tuned model gave fluent but invented facts on new questions, while the RAG app answers from the documents and can say "I could not find this", but only when the prompt and the retrieval work well together.

## Learning Outcomes
- I learned why a large document is split into smaller chunks: it lets the system pick out only the relevant pieces of information.
- I learned that embeddings turn text into numbers (vectors), so documents can be searched by meaning instead of exact words.
- I learned that the retriever's job is to find the chunks that best match the question, and that the final answer depends on both the retriever and the LLM.

## AI Use Declaration (this lab)
I followed the lab sheet. I used Claude to explain the RAG steps, to give me the code for `ingest.py`, `rag_pipeline.py` and `app.py` (I pasted and ran it myself), to help with debugging, and to check and format this README. ✏️ CONFIRM: if you also used another AI tool (for example Gemini) for any wording here, add one sentence saying so, then delete this line. I ran all the tests and took all the screenshots myself.