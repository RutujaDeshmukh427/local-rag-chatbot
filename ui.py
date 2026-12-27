"""Streamlit chat interface: streamlit run ui.py"""
import time
from pathlib import Path

import streamlit as st

import config
from core import get_client
from ingest import ingest_pdf, reset_collection
from rag import page_label, rag_stream

st.set_page_config(page_title="Local On-Device AI Assistant", page_icon="🤖")
st.title("🤖 Local On-Device AI Assistant")
st.caption(f"100% Offline RAG · Qdrant + Ollama ({config.LLM_MODEL}) · Zero Cloud APIs")

try:
    client = get_client()
    has_collection = client.collection_exists(config.COLLECTION_NAME)
except Exception:
    st.error("Qdrant is not responding. If using server mode, run `docker compose up -d`.")
    st.stop()

# ----- Sidebar: Documents -----
with st.sidebar:
    st.header("📄 Knowledge Base")
    default_pdf = Path(config.DEFAULT_PDF)
    if default_pdf.exists() and st.button(f"Index Default ({default_pdf.name})"):
        with st.spinner("Indexing default syllabus PDF..."):
            try:
                n = ingest_pdf(str(default_pdf), default_pdf.name)
                st.success(f"Indexed {n} passages from {default_pdf.name}.")
                has_collection = True
            except ValueError as e:
                st.error(str(e))

    uploaded = st.file_uploader("Upload a PDF (40+ pages recommended)", type="pdf")
    if uploaded and st.button("Index Uploaded PDF"):
        with st.spinner("Indexing PDF..."):
            try:
                n = ingest_pdf(uploaded, uploaded.name)
                st.success(f"Indexed {n} passages from {uploaded.name}.")
                has_collection = True
            except ValueError as e:
                st.error(str(e))

    if has_collection:
        st.caption(f"Indexed passages: {client.count(config.COLLECTION_NAME).count}")
    else:
        st.info("No document indexed yet. Click 'Index Default' or upload a PDF.")

    if st.button("🗑️ Clear Knowledge Base"):
        reset_collection()
        st.session_state.messages = []
        st.rerun()


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)} passage(s) used)"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']} — {page_label(s)}** (similarity: `{s['score']:.3f}`)")
            st.caption(s["text"])


# ----- Chat -----
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("latency"):
            st.caption(f"Response time: {m['latency']:.2f}s")
        if m.get("sources"):
            show_sources(m["sources"])

if question := st.chat_input("Ask a question about the document…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            t0 = time.perf_counter()
            with st.spinner("Searching document and generating local answer..."):
                sources, stream = rag_stream(question)
            answer = st.write_stream(stream)
            latency = time.perf_counter() - t0
            st.caption(f"Response time: {latency:.2f}s")
            if sources:
                show_sources(sources)
        except Exception as e:
            answer, sources, latency = "", [], None
            st.error(
                f"Error: {e}\n\nMake sure Ollama is running and `{config.LLM_MODEL}` is pulled."
            )

    if answer:
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources, "latency": latency}
        )
