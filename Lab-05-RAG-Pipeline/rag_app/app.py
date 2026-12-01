import tempfile
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline import ask, get_vectorstore

st.set_page_config(page_title="PUSL3205 Course Tutor", page_icon="🎓")
st.title("PUSL3205 Course Tutor (RAG)")
st.caption("Answers come only from the course PDFs. Runs locally with Ollama.")


@st.cache_resource
def load_store():
    return get_vectorstore()


vs = load_store()

with st.sidebar:
    st.header("Add documents")
    uploaded = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Add to knowledge base") and uploaded:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        total = 0
        for f in uploaded:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(f.getvalue())
                path = tmp.name
            pages = PyMuPDFLoader(path).load()
            for p in pages:
                p.metadata["source"] = f.name
            chunks = splitter.split_documents(pages)
            vs.add_documents(chunks)
            total += len(chunks)
            try:
                Path(path).unlink()
            except OSError:
                pass
        st.success(f"Added {total} chunks from {len(uploaded)} file(s).")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.write(s)

if question := st.chat_input("Ask a question about the course"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the course materials..."):
            answer, docs = ask(question, vs)
        st.markdown(answer)
        sources = sorted(
            {f"{d.metadata['source']}, page {d.metadata['page'] + 1}" for d in docs}
        )
        with st.expander("Sources"):
            for s in sources:
                st.write(s)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )