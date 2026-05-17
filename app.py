import streamlit as st
from src.ingestion import ingest_document
from src.retrieval import retrieve_relevant_chunks
from src.generation import generate_answer

st.set_page_config(page_title="FinRAG — Financial Document Q&A", layout="wide")
st.title("📊 FinRAG — Financial Document Q&A")
st.caption("Upload an annual report, earnings release, or any financial PDF. Ask questions. Get cited answers.")

# --- Sidebar: Document Upload ---
with st.sidebar:
    st.header("📁 Upload Document")
    uploaded_file = st.file_uploader("Upload a financial PDF", type=["pdf"])

    if uploaded_file:
        doc_name = uploaded_file.name
        if st.button("Ingest Document"):
            with st.spinner("Extracting text, chunking, and embedding..."):
                try:
                    n_chunks = ingest_document(uploaded_file, doc_name)
                    st.success(f"✅ Done! {n_chunks} chunks stored from '{doc_name}'.")
                except ValueError as e:
                    st.error(str(e))

# --- Main: Q&A Interface ---
st.divider()
question = st.text_input("Ask a question about your uploaded document:", placeholder="What was the revenue growth in FY2024?")

if st.button("Get Answer") and question:
    with st.spinner("Retrieving relevant passages..."):
        chunks = retrieve_relevant_chunks(question, k=4)

    if not chunks:
        st.warning("No relevant chunks found. Try ingesting a document first.")
    else:
        with st.spinner("Generating grounded answer..."):
            result = generate_answer(question, chunks)

        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader("📎 Retrieved Sources")
        for s in result["sources"]:
            st.markdown(f"- **{s['source']}** — Chunk {s['chunk']} (similarity score: `{s['score']}`)")