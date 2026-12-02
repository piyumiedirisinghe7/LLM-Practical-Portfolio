import csv
import time

from rag_pipeline import ask, get_vectorstore

TESTS = [
    ("What does QLoRA reduce compared to LoRA?", "in-scope"),
    ("What is LoRA?", "in-scope"),
    ("What does PEFT stand for?", "in-scope"),
    ("Which command installs the Python libraries for the RAG lab?", "in-scope"),
    ("How do I check that the Ollama service is running?", "in-scope"),
    ("What is the purpose of a vector database in RAG?", "in-scope"),
    ("Which embedding model is used in the RAG lab?", "in-scope"),
    ("Which word-level metrics are commonly used to evaluate generated text?", "in-scope"),
    ("Who won the 2022 football world cup?", "out-of-scope"),
    ("What is the capital of France?", "out-of-scope"),
]

vs = get_vectorstore()
rows = []
for question, kind in TESTS:
    start = time.time()
    answer, docs = ask(question, vs)
    seconds = round(time.time() - start, 1)
    sources = "; ".join(
        sorted({f"{d.metadata['source']} p{d.metadata['page'] + 1}" for d in docs})
    )
    print(f"\nQ: {question}\nA: {answer}\nSources: {sources}\nTime: {seconds}s")
    rows.append([question, kind, answer.replace("\n", " "), sources, seconds, ""])

with open("eval_results.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "type", "answer", "sources", "seconds", "my_label"])
    writer.writerows(rows)
print("\nSaved eval_results.csv")