"""
Streamlit UI for the Autonomous Research Analyst.

Run with:
    streamlit run app.py
"""
import os
import sys
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.dirname(__file__))
from agents.research_agent import run_research
from tools.rag_tool import ingest_documents, _get_collection, DOCS_PATH

st.set_page_config(
    page_title="Autonomous Research Analyst",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Autonomous Research Analyst")
st.caption(
    "An agentic AI system that plans research, searches the live web, "
    "retrieves from your local documents, and writes a cited report."
)

# --- Sidebar: document management ---
with st.sidebar:
    st.header("📄 Knowledge Base")

    try:
        collection = _get_collection()
        doc_count = collection.count()
    except Exception:
        doc_count = 0

    st.metric("Chunks in knowledge base", doc_count)

    uploaded_files = st.file_uploader(
        "Upload documents (.pdf or .txt)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        os.makedirs(DOCS_PATH, exist_ok=True)
        for uf in uploaded_files:
            save_path = os.path.join(DOCS_PATH, uf.name)
            with open(save_path, "wb") as f:
                f.write(uf.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s) to data/docs/")

        if st.button("Ingest uploaded documents into knowledge base"):
            with st.spinner("Ingesting documents..."):
                ingest_documents()
            st.success("Ingestion complete!")
            st.rerun()

    st.divider()
    st.caption(
        "Tip: mention 'according to my documents' in your question to "
        "encourage the agent to search your local knowledge base."
    )

# --- Main: research question input ---
question = st.text_area(
    "Research question",
    placeholder="e.g. What are the latest developments in renewable energy storage?",
    height=80,
)

col1, col2 = st.columns([1, 5])
with col1:
    run_button = st.button("Run Research", type="primary", use_container_width=True)

if run_button and question.strip():
    log_container = st.expander("🧠 Agent reasoning log", expanded=True)
    report_container = st.container()

    log_lines = []

    class StreamlitLogger:
        """Captures print() output from run_research and shows it live."""
        def write(self, text):
            if text.strip():
                log_lines.append(text)
                log_container.text("\n".join(log_lines))

        def flush(self):
            pass

    old_stdout = sys.stdout
    sys.stdout = StreamlitLogger()

    try:
        with st.spinner("Researching..."):
            report = run_research(question.strip(), verbose=True)
    finally:
        sys.stdout = old_stdout

    with report_container:
        st.markdown("## 📊 Final Report")
        st.markdown(report)

        st.download_button(
            "Download report as Markdown",
            data=report,
            file_name="research_report.md",
            mime="text/markdown",
        )

elif run_button:
    st.warning("Please enter a research question first.")