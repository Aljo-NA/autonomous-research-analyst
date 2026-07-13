
# Autonomous Research Analyst — Project Report

## Overview

The Autonomous Research Analyst is an agentic AI system that takes a natural-language
research question and autonomously:

1. Plans what information it needs
2. Decides which tool to use (live web search or local document retrieval)
3. Gathers information across multiple steps, refining its approach as it goes
4. Cross-checks facts and flags contradictions or gaps
5. Produces a structured, cited report

This project was built to demonstrate three core concepts from modern applied AI:
**Large Language Models (LLMs)**, **Retrieval-Augmented Generation (RAG)**, and
**Agentic AI systems** — combined into one working pipeline rather than three
isolated demos.

## Architecture
User Question
│
▼
┌─────────────────────────────────────────────┐
│ Agent Loop (LLM) │
│ Decides: search web? retrieve docs? or done? │
└─────────────────────────────────────────────┘
│ │
▼ ▼
┌──────────────┐ ┌──────────────────┐
│ Web Search │ │ Document Retrieval│
│ (Tavily API) │ │ (ChromaDB / RAG) │
└──────────────┘ └──────────────────┘
│ │
└──────────┬───────────────┘
▼
Agent synthesizes findings,
resolves contradictions,
writes cited report
│
▼
Final Report (Markdown)

**Tech stack:**
- **LLM & tool orchestration**: Groq API (`openai/gpt-oss-20b`), using OpenAI-compatible
  function calling
- **RAG**: ChromaDB (persistent local vector store) with built-in embeddings,
  chunking PDFs/text files ingested from `data/docs/`
- **Web search**: Tavily API, purpose-built for AI agent consumption
- **UI**: Streamlit (upload documents, ask questions, view live agent reasoning)
- **Language**: Python, no agent framework (LangChain, etc.) — the tool-calling
  loop was built directly against the Groq API to demonstrate understanding of
  the underlying mechanics rather than relying on a framework's abstractions.

## Design Decisions

**Why Groq instead of a paid API?**
The project was built entirely on free-tier infrastructure (Groq + Tavily),
which meant working within real constraints: rate limits, token budgets, and
open-weight model behavior. This was a deliberate choice to keep the project
accessible and reproducible without requiring billing setup — and it surfaced
genuinely useful engineering lessons (see below).

**Why no LangChain/agent framework?**
Building the tool-calling loop manually (rather than using a framework) made
the actual mechanics of agentic AI explicit: how tool schemas are defined, how
tool results get fed back into the conversation, and how the model decides
when to stop. This was a deliberate tradeoff — more code, but more transparency
about what an "agent" actually is under the hood.

## Challenges & Learnings

Building this surfaced several real-world problems that don't show up in
toy/tutorial examples — these were, if anything, the most valuable part of
the project.

### 1. Open-weight models don't always call tools correctly
Early versions used `llama-3.3-70b-versatile`. Instead of using the model
provider's structured tool-calling mechanism, it would sometimes write a tool
call as plain text inside its response content, e.g.:
<function=web_search={"query": "..."}></function>

This caused the initial code to either crash (the API rejected the malformed
request) or silently treat the garbled text as a final answer.

**Fix applied:** switched to `openai/gpt-oss-120b` and later `openai/gpt-oss-20b`
(more reliable structured tool calling), and added a regex-based fallback
parser that detects this malformed pattern and manually executes the intended
tool call rather than discarding it. This makes the system resilient even when
a model doesn't perfectly follow the tool-calling protocol — a realistic
concern when working with any non-frontier model in production.

### 2. Free-tier token budgets are tight, and context grows fast
The larger model (`gpt-oss-120b`) has an 8,000 tokens/minute free-tier limit.
Since each web search result gets added to the conversation history (and the
agent may call tools multiple times per question), the accumulated context
exceeded this limit within a handful of turns, causing `413` rate-limit errors.

**Fix applied:**
- Switched to the smaller `gpt-oss-20b` model, which has a much higher
  free-tier throughput
- Reduced the number and size of search results returned per tool call
  (fewer results, shorter excerpts)
- Added a rate-limit-aware retry that waits and trims older context from
  the conversation history rather than failing outright
- Capped the number of tool calls per question in the system prompt, so the
  agent converges on an answer instead of searching indefinitely

This is directly analogous to context-window and cost management challenges
that show up in production agentic systems at any scale.

### 3. Agents can loop without making progress
Without explicit guidance, the agent sometimes issued 5+ near-duplicate search
queries without ever concluding it had enough information — a common failure
mode in agentic systems sometimes called "tool-call thrashing."

**Fix applied:** the system prompt now explicitly caps tool calls at 3 per
question and instructs the model that a good report from partial information
is better than endless searching. This is a simple but effective form of
prompt-level guardrails around agent behavior.

## Results

The system successfully:
- Answers open-ended research questions using live web search with cited sources
- Answers questions about uploaded documents using RAG, and correctly reports
  when requested information is *not* present in the knowledge base (rather
  than hallucinating an answer)
- Recovers gracefully from malformed model outputs and rate limits
- Provides a usable web interface for non-technical demoing

## Possible Future Work
- Multi-agent split (separate planner / researcher / writer roles)
- Source credibility weighting and per-finding confidence scores
- Swap in a frontier model (e.g. via a paid API) for a quality comparison
  against the free-tier open-weight models used here
- Deploy as a public demo (Streamlit Community Cloud)
