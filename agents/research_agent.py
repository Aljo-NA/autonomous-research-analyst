"""
Core agentic loop. This is where the "agentic AI" part of the project lives:
the model decides, turn by turn, whether to search the web, retrieve from
local docs, or stop and write the final report.

Uses Groq's OpenAI-compatible chat completions API for fast, free inference.
"""
import os
import sys
import json
import re
import time
from groq import Groq

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from tools.web_search import web_search, WEB_SEARCH_TOOL_SCHEMA
from tools.rag_tool import retrieve_documents, RAG_TOOL_SCHEMA

# gpt-oss-20b: smaller than 120b, but far higher free-tier token throughput,
# and still reliable at structured tool calling. The 120b model's 8K TPM
# free-tier cap gets exhausted fast once tool results accumulate in context.
MODEL = "openai/gpt-oss-20b"
MAX_TURNS = 8  # safety cap so the agent can't loop forever

SYSTEM_PROMPT = """You are an autonomous research analyst. Given a user's research
question, you must:

1. Break the question down and decide what information you need.
2. Use the available tools (web_search, retrieve_documents) to gather that
   information. Call tools AT MOST 3 times total across the whole task --
   plan your queries carefully rather than searching repeatedly.
3. Cross-check facts across the sources you gathered. If sources disagree,
   note the disagreement explicitly rather than picking one silently.
4. After your tool calls (or sooner, if you already have enough), STOP calling
   tools and write a final structured report with:
   - A short executive summary
   - Key findings (as bullet points), each with an inline citation like [Web Source 1] or [Doc Source 2]
   - A "Sources" section listing everything you used
   - A "Confidence & Caveats" section noting any gaps or contradictions

Do not call a tool again just to rephrase a query you already tried -- work
with what you have and write the report. It is much better to submit a good
report from partial information than to keep searching indefinitely.
"""

TOOLS = [WEB_SEARCH_TOOL_SCHEMA, RAG_TOOL_SCHEMA]

# Some Groq models occasionally write a tool call as plain text instead of
# using the structured tool_calls field, e.g.:
#   <function=web_search={"query": "..."}></function>
#   <function\web_search {"query": "..."} </function>
# This regex catches that pattern so we can execute it manually instead of
# treating the garbled text as the final answer.
_PSEUDO_CALL_PATTERN = re.compile(
    r"<function[=\\]?\s*(\w+)\s*[=\s]*(\{[^{}]*\})", re.DOTALL
)


def _extract_pseudo_tool_call(content: str):
    """Returns (tool_name, args_dict) if content contains a malformed
    plain-text tool call, otherwise None."""
    if not content:
        return None
    match = _PSEUDO_CALL_PATTERN.search(content)
    if not match:
        return None
    tool_name = match.group(1)
    try:
        args = json.loads(match.group(2))
    except json.JSONDecodeError:
        return None
    return tool_name, args


def _execute_tool(tool_name: str, tool_args: dict) -> str:
    if tool_name == "web_search":
        query = tool_args.get("query")
        if not query:
            return "Error: web_search requires a 'query' argument."
        return web_search(query)
    elif tool_name == "retrieve_documents":
        query = tool_args.get("query")
        if not query:
            return "Error: retrieve_documents requires a 'query' argument."
        return retrieve_documents(query)
    else:
        return f"Unknown tool: {tool_name}"


def run_research(question: str, verbose: bool = True) -> str:
    """
    Runs the full agent loop for a research question and returns the final
    report text.
    """
    client = Groq()  # reads GROQ_API_KEY from env

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for turn in range(MAX_TURNS):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=2048,
            )
        except Exception as e:
            error_str = str(e)
            is_rate_limit = "rate_limit_exceeded" in error_str or "413" in error_str

            if is_rate_limit:
                if verbose:
                    print(f"[Rate limit hit on turn {turn + 1}] Waiting 20s and trimming context...")
                time.sleep(20)
                # Trim oldest tool results to shrink the request size, keeping
                # the system prompt and original question intact.
                if len(messages) > 4:
                    messages = [messages[0], messages[1]] + messages[-2:]
            else:
                if verbose:
                    print(f"[API error on turn {turn + 1}]: {e}")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was invalid. Only use the "
                            "structured tool-calling mechanism -- do not write "
                            "function calls as plain text."
                        ),
                    }
                )
            continue

        msg = response.choices[0].message
        tool_calls = msg.tool_calls

        if not tool_calls:
            # Check if the model wrote a malformed pseudo tool-call as plain
            # text instead of using structured tool_calls -- if so, execute
            # it manually rather than treating the garbled text as the answer.
            pseudo_call = _extract_pseudo_tool_call(msg.content)
            if pseudo_call:
                tool_name, tool_args = pseudo_call
                if verbose:
                    print(f"\n--- Recovered malformed tool call (turn {turn + 1}) ---")
                    print(f"[Tool call, recovered] {tool_name}({tool_args})")

                result_text = _execute_tool(tool_name, tool_args)

                # Feed it back as a normal conversation turn (not a "tool"
                # role, since we have no valid tool_call_id to attach it to)
                messages.append({"role": "assistant", "content": msg.content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Tool result for {tool_name}:\n{result_text}\n\n"
                            "Remember: use the structured tool-calling "
                            "mechanism for any further tool calls, not plain "
                            "text."
                        ),
                    }
                )
                continue

            # Model decided it's done -> this is the final report
            if verbose:
                print(f"\n--- Final answer (turn {turn + 1}) ---")
            return msg.content or ""

        if verbose:
            print(f"\n--- Agent reasoning (turn {turn + 1}) ---")
            if msg.content:
                print(msg.content)

        # Append the assistant's tool-call request to history
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        # Execute each requested tool call and feed results back
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}

            if verbose:
                print(f"[Tool call] {tc.function.name}({args})")

            result_text = _execute_tool(tc.function.name, args)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_text,
                }
            )

    return "Reached max turns without a final answer. Consider raising MAX_TURNS."


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    q = input("Research question: ")
    report = run_research(q)
    print("\n\n=== FINAL REPORT ===\n")
    print(report)