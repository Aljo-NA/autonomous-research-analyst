"""
RAG tool - ingests local documents (PDF/TXT) into ChromaDB and lets the
agent retrieve relevant chunks. Uses ChromaDB's built-in embedding function
so you don't need a separate embeddings API call.
"""
import os
import chromadb
from pypdf import PdfReader

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
DOCS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "docs")
COLLECTION_NAME = "research_docs"

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=DB_PATH)
        _collection = _client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
    """Simple sliding-window chunking by characters."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


def _read_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def ingest_documents():
    """
    Reads every file in data/docs/ (.pdf or .txt), chunks it, and stores
    it in ChromaDB. Run this once after adding new documents.
    """
    collection = _get_collection()
    files = [f for f in os.listdir(DOCS_PATH) if f.lower().endswith((".pdf", ".txt"))]

    if not files:
        print(f"No documents found in {DOCS_PATH}. Add PDFs or .txt files there.")
        return

    doc_id_counter = 0
    for filename in files:
        filepath = os.path.join(DOCS_PATH, filename)
        if filename.lower().endswith(".pdf"):
            text = _read_pdf(filepath)
        else:
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()

        chunks = _chunk_text(text)
        ids = [f"{filename}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": filename, "chunk_index": i} for i in range(len(chunks))]

        # Chroma will auto-embed using its default embedding function
        collection.upsert(documents=chunks, ids=ids, metadatas=metadatas)
        doc_id_counter += len(chunks)
        print(f"Ingested {filename}: {len(chunks)} chunks")

    print(f"Done. Total chunks in DB: {collection.count()}")


def retrieve_documents(query: str, n_results: int = 4) -> str:
    """
    Retrieve the most relevant document chunks for a query.
    This is the function the agent calls for RAG lookups.
    """
    collection = _get_collection()
    if collection.count() == 0:
        return "No documents have been ingested yet. Run ingest_documents() first."

    results = collection.query(query_texts=[query], n_results=n_results)

    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not docs:
        return f"No relevant document chunks found for: {query}"

    formatted = []
    for i, (doc, meta) in enumerate(zip(docs, metadatas), 1):
        source = meta.get("source", "unknown")
        formatted.append(f"[Doc Source {i}: {source}]\n{doc}\n")
    return "\n---\n".join(formatted)


# Tool schema for Groq's OpenAI-compatible function-calling API
RAG_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "retrieve_documents",
        "description": (
            "Search the local knowledge base of ingested documents (PDFs/text files "
            "the user has uploaded) for relevant passages. Use this for grounding "
            "answers in the user's own source material."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to search for in the local documents.",
                }
            },
            "required": ["query"],
        },
    },
}


if __name__ == "__main__":
    ingest_documents()
