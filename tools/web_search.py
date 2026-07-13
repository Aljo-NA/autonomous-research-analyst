"""
Web search tool - wraps Tavily API for the agent to call.
Tavily is built specifically for AI agents (returns clean, concise results).
"""
import os
from tavily import TavilyClient

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("TAVILY_API_KEY not set in environment/.env")
        _client = TavilyClient(api_key=api_key)
    return _client


def web_search(query: str, max_results: int = 3) -> str:
    """
    Search the web for a query and return a formatted string of results.
    This is the function the agent calls when it decides it needs live web info.
    """
    client = _get_client()
    response = client.search(
        query=query,
        max_results=max_results,
        include_answer=False,
    )

    results = response.get("results", [])
    if not results:
        return f"No web results found for: {query}"

    formatted = []
    for i, r in enumerate(results, 1):
        formatted.append(
            f"[Web Source {i}] {r.get('title', 'Untitled')}\n"
            f"URL: {r.get('url', 'N/A')}\n"
            f"Content: {r.get('content', '')[:400]}\n"
        )
    return "\n---\n".join(formatted)


# Tool schema for Groq's OpenAI-compatible function-calling API
WEB_SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the live web for current information. Use this when you need "
            "up-to-date facts, news, or information not found in the local document "
            "knowledge base."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Be specific and focused.",
                }
            },
            "required": ["query"],
        },
    },
}
