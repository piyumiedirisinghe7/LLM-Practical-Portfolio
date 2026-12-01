from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

DB_DIR = "chroma_db"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

PROMPT = ChatPromptTemplate.from_template(
    """You are a teaching assistant for the university module PUSL3205
(Large Language Models and Generative AI).
Answer the question using ONLY the context below.
Rules:
- Do not use any outside knowledge.
- Do not expand or define acronyms unless the context itself defines them.
- If the context does not clearly contain the answer, reply exactly:
  "I could not find this in the course materials."

Context:
{context}

Question: {question}

Answer:"""
)


def get_vectorstore():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
        collection_name="university_docs",
    )


def format_context(docs):
    parts = []
    for d in docs:
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", 0) + 1  # PyMuPDF pages start at 0
        parts.append(f"[{source}, page {page}]\n{d.page_content}")
    return "\n\n".join(parts)


def ask(question, vectorstore, k=6):
    docs = vectorstore.similarity_search(question, k=k)
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    chain = PROMPT | llm
    answer = chain.invoke(
        {"context": format_context(docs), "question": question}
    ).content
    return answer, docs


if __name__ == "__main__":
    vs = get_vectorstore()
    questions = [
        "What does QLoRA reduce compared to LoRA?",
        "Which command installs the Python libraries for the RAG lab?",
        "What is the purpose of a vector database in RAG?",
        "Who won the 2022 football world cup?",
    ]
    for q in questions:
        answer, docs = ask(q, vs)
        print("\nQ:", q)
        print("A:", answer)
        print("Sources:", sorted({f"{d.metadata['source']} p{d.metadata['page'] + 1}" for d in docs}))