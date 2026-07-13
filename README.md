# Autonomous Research Analyst

An agentic AI system that takes a research question, plans its own research
strategy, gathers information from **live web search** and a **local RAG
knowledge base**, cross-checks sources, and writes a structured, cited report.

Built for: Aljo's Big Data / GenAI bootcamp capstone project.

## What it demonstrates
- **Agentic AI**: the model decides which tool to call, when to stop, and
  loops until it has enough information (not a fixed pipeline).
- **RAG**: your own documents are chunked, embedded, and retrieved via ChromaDB.
- **Tool use**: Groq's OpenAI-compatible tool-calling API (running `gpt-oss-20b`)
  orchestrates two tools (web search via Tavily, and document retrieval).
- **Synthesis**: the agent reconciles conflicting information across sources
  and flags gaps rather than hallucinating certainty.

See `PROJECT_REPORT.md` for the full architecture writeup and a breakdown of
real debugging challenges encountered (malformed tool calls, rate limits,
agent convergence) and how they were solved.

## Setup

1. **Install dependencies**
```bash
   pip install -r requirements.txt
```

2. **Get API keys (both free, no credit card needed)**
   - Groq: https://console.groq.com/keys
   - Tavily: https://tavily.com

3. **Set up environment**
```bash
   cp .env.example .env
   # then edit .env and paste in your two API keys
```

4. **Add documents (optional, for RAG)**
   Drop PDFs or `.txt` files into `data/docs/`, then run:
```bash
   python tools/rag_tool.py
```
   This ingests them into ChromaDB (`data/chroma_db/`).
   (Alternatively, upload documents directly through the Streamlit UI sidebar.)

5. **Run it**

   **Web UI (recommended for demos):**
```bash
   streamlit run app.py
```
   Opens a browser tab where you can upload documents, ask questions, and
   watch the agent's reasoning live.

   **CLI:**
```bash
   python main.py "What are the latest developments in small language models?"
```
   Or run without arguments for an interactive prompt.

## Project structure
research-analyst/
├── agents/
│   └── research_agent.py   # the agent loop (planning + tool orchestration)
├── tools/
│   ├── web_search.py        # Tavily wrapper
│   └── rag_tool.py          # ChromaDB ingestion + retrieval
├── data/
│   ├── docs/                 # put your source PDFs/txt here
│   └── chroma_db/            # vector DB (auto-created)
├── output/
│   └── latest_report.md      # saved after each CLI run
├── app.py                    # Streamlit web UI
├── main.py                   # CLI entry point
├── PROJECT_REPORT.md          # full architecture + challenges writeup
└── requirements.txt

## Future work
- Source credibility weighting
- Confidence scores per finding
- Multi-agent split (planner / researcher / writer as separate roles)
- Deploy live demo (Streamlit Cloud / Render)
- Compare free-tier open-weight models against a frontier model for quality