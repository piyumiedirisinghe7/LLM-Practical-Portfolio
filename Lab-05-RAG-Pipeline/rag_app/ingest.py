from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
EMBED_MODEL = "qwen3-embedding:0.6b"


def load_pdfs(folder):
    docs = []
    for pdf in sorted(folder.glob("*.pdf")):
        pages = PyMuPDFLoader(str(pdf)).load()
        for page in pages:
            page.metadata["source"] = pdf.name
        docs.extend(pages)
        print(f"Loaded {pdf.name}: {len(pages)} pages")
    return docs


def main():
    docs = load_pdfs(DATA_DIR)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    print(f"{len(docs)} pages -> {len(chunks)} chunks")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=DB_DIR,
        collection_name="university_docs",
    )
    print("Ingestion complete. Vector store saved in", DB_DIR)


if __name__ == "__main__":
    main()