import streamlit as st
from rag_engine import RAGEngine, extract_file_text

st.set_page_config(page_title="BioMedRAG", page_icon="🧬", layout="wide")
st.title("🧬 BioMedRAG")
st.caption("Biomedical document question-answering with Retrieval-Augmented Generation")

@st.cache_resource
def get_engine():
    return RAGEngine()

engine = get_engine()

with st.sidebar:
    st.header("1. Add knowledge")
    uploaded = st.file_uploader(
        "Upload PDF or TXT research documents",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    if st.button("Process uploaded documents", type="primary", disabled=not uploaded):
        total_chunks = 0
        with st.spinner("Extracting, chunking and indexing documents..."):
            for file in uploaded:
                try:
                    text = extract_file_text(file.name, file.getvalue())
                    count = engine.add_text(text, source_name=file.name)
                    total_chunks += count
                except Exception as exc:
                    st.error(f"Could not process {file.name}: {exc}")
        st.success(f"Indexed {total_chunks} text chunks.")
    st.divider()
    st.header("2. Settings")
    top_k = st.slider("Retrieved passages", min_value=1, max_value=8, value=4)
    st.caption("Tip: start with 2–3 open-access biomedical PDFs or the included sample document.")
    st.divider()
    st.caption("Gemini API key is optional. Without it, the app returns retrieved evidence passages.")

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("Ask your documents")
    question = st.text_area(
        "Enter a question",
        placeholder="For example: What are hydrogels and how are they used in drug delivery?",
        height=100
    )
    if st.button("Ask BioMedRAG", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching documents and preparing an answer..."):
                try:
                    result = engine.ask(question, n_results=top_k)
                    st.markdown("### Answer")
                    st.write(result["answer"])
                    st.markdown("### Retrieved evidence")
                    if result["sources"]:
                        for i, item in enumerate(result["sources"], 1):
                            with st.expander(f"Passage {i} — {item['source']} (distance: {item['distance']})"):
                                st.write(item["text"])
                    else:
                        st.info("No passages were found. Upload and process documents first.")
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")

with col2:
    st.subheader("System status")
    st.metric("Indexed passages", engine.count())
    st.markdown("""
    **Pipeline**
    1. PDF/TXT extraction
    2. Text chunking
    3. HuggingFace embeddings
    4. ChromaDB similarity search
    5. Grounded answer generation
    """)
    st.info("The MCP server is a separate process. Start it using the command in README.md.")
