# src/pipeline/agent.py
#
# WHY:  Standard RAG is single-shot: query → retrieve → generate.
#       This fails when:
#         • The first retrieval doesn't have enough context
#         • The answer requires synthesising information from multiple files
#         • The user asks "where is X defined?" — the agent needs to search,
#           find the reference, then follow it to the definition
#
#       Agentic RAG gives the LLM a toolbox and lets it decide how many
#       retrieval steps it needs.  The LLM calls tools in a loop until
#       it has enough context to answer.
#
# WHAT: CodeAgent provides four tools to Claude:
#         • search_code(query)          — semantic + BM25 hybrid search
#         • grep_exact(pattern)         — exact-match keyword search
#         • read_file(file_path)        — read the full content of a file
#         • find_references(symbol)     — find all usages of a function/class
#
#       The agent loop:
#         1. Send user question + tools to Claude
#         2. If Claude calls a tool → execute it → append result → repeat
#         3. If Claude returns a text response → done
#
# HOW:  Uses the Anthropic tool_use API.
#       Tool definitions follow the Anthropic JSON schema format.
#       We cap at `max_iterations` to prevent infinite loops.

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import anthropic
from loguru import logger

from src.config.settings import Settings
from src.retrieval.retriever import CodeRetriever, RetrievedChunk
from src.vectorstore.chroma_store import ChromaVectorStore

# Maximum agent iterations before forcing a final answer
MAX_ITERATIONS = 8

_AGENT_SYSTEM_PROMPT = """\
You are an expert code assistant with access to tools for searching a codebase.

When answering a question:
1. Use search_code for semantic queries ("how does retry work")
2. Use grep_exact for specific identifiers ("ERR_INSUFFICIENT_FUNDS", function names)
3. Use read_file when you need the full context of a specific file
4. Use find_references to find all usages of a function or class
5. Combine tools as needed — do multiple searches before concluding
6. Once you have enough context, provide a complete, well-cited answer

Always cite the file path when referencing code.
If you cannot find relevant information after 3 tool calls, say so honestly."""

# ─── Tool definitions (Anthropic tool_use schema) ─────────────────────────────

TOOL_DEFINITIONS = [
    {
        "name": "search_code",
        "description": (
            "Semantic search over the indexed codebase. "
            "Use for natural-language queries about code behaviour or structure."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search query",
                },
                "language": {
                    "type": "string",
                    "description": "Optional: filter by language (Python, Go, TypeScript…)",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "grep_exact",
        "description": (
            "Exact keyword/identifier search.  Use for specific function names, "
            "error codes, variable names, or unique strings."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Exact term or identifier to search for",
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the full content of a specific file from the codebase.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path to the file (e.g. 'src/utils/retry.py')",
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "find_references",
        "description": (
            "Find all code chunks that reference a specific symbol "
            "(function name, class name, variable)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "The function, class, or variable name to find references for",
                },
            },
            "required": ["symbol"],
        },
    },
]


@dataclass
class AgentResponse:
    """The final response from the agentic RAG loop."""

    answer: str
    tool_calls: list[dict]        # Record of all tool calls made
    iterations: int               # How many loops were needed
    sources: list[RetrievedChunk] # Deduplicated chunks used across all tool calls


class CodeAgent:
    """
    Agentic RAG: Claude with a tool-calling loop over the codebase.

    Unlike the standard RAGPipeline (one-shot retrieve → generate),
    the agent decides how many retrieval steps it needs and which tools
    to use based on what it finds.

    Usage:
        agent = CodeAgent(settings, vector_store, repo_root)
        response = agent.run("Where is the database connection pool initialised?")
        print(response.answer)
        print(f"Used {response.iterations} iterations, called {len(response.tool_calls)} tools")
    """

    def __init__(
        self,
        settings: Settings,
        vector_store: ChromaVectorStore,
        repo_root: Optional[Path] = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.repo_root = repo_root
        self._retriever = CodeRetriever(vector_store, top_k=5)
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    # ─── Tool implementations ─────────────────────────────────────────────────

    def _tool_search_code(self, query: str, language: Optional[str] = None) -> str:
        """Execute semantic search and format results as text."""
        chunks = self._retriever.retrieve(
            query=query,
            language_filter=language,
            use_mmr=True,
        )
        if not chunks:
            return "No relevant code found for this query."

        parts = []
        for chunk in chunks:
            parts.append(
                f"### `{chunk.file_path}` (chunk {chunk.chunk_index + 1})\n"
                f"```{chunk.language.lower()}\n{chunk.content}\n```"
            )
        return "\n\n".join(parts)

    def _tool_grep_exact(self, pattern: str) -> str:
        """BM25-based exact keyword search."""
        from src.retrieval.bm25_store import BM25Store
        # Use BM25 via the vector store's similarity search with exact terms
        results = self.vector_store.similarity_search(query=pattern, k=5)
        if not results:
            return f"No exact matches found for '{pattern}'."

        parts = []
        for content, meta, score in results:
            if pattern.lower() in content.lower():  # Extra exactness filter
                parts.append(
                    f"### `{meta.get('file_path', 'unknown')}` "
                    f"(score={score:.3f})\n"
                    f"```\n{content[:500]}\n```"
                )
        if not parts:
            return f"Pattern '{pattern}' not found as exact match in any chunk."
        return "\n\n".join(parts[:3])

    def _tool_read_file(self, file_path: str) -> str:
        """Read full file content from disk."""
        if self.repo_root is None:
            return "Error: repo_root not configured — cannot read files from disk."

        full_path = self.repo_root / file_path
        if not full_path.exists():
            # Try case-insensitive search
            return f"Error: file '{file_path}' not found in the indexed repository."

        try:
            content = full_path.read_text(encoding="utf-8", errors="ignore")
            if len(content) > 8000:
                content = content[:8000] + "\n…[file truncated at 8000 chars]"
            return f"### Full content of `{file_path}`\n```\n{content}\n```"
        except OSError as exc:
            return f"Error reading '{file_path}': {exc}"

    def _tool_find_references(self, symbol: str) -> str:
        """Find all chunks that reference a given symbol."""
        results = self.vector_store.similarity_search(query=symbol, k=10)
        refs = [
            (content, meta, score)
            for content, meta, score in results
            if symbol in content
        ]
        if not refs:
            return f"No references to '{symbol}' found."

        parts = []
        for content, meta, score in refs[:5]:
            parts.append(f"### `{meta.get('file_path', 'unknown')}`\n```\n{content[:400]}\n```")
        return f"Found {len(refs)} reference(s) to '{symbol}':\n\n" + "\n\n".join(parts)

    # ─── Tool dispatch ────────────────────────────────────────────────────────

    def _execute_tool(self, tool_name: str, tool_input: dict) -> str:
        """Route a tool_use call to the appropriate implementation."""
        logger.info(f"Agent executing tool: {tool_name}({json.dumps(tool_input)[:100]})")
        try:
            if tool_name == "search_code":
                return self._tool_search_code(
                    query=tool_input["query"],
                    language=tool_input.get("language"),
                )
            elif tool_name == "grep_exact":
                return self._tool_grep_exact(tool_input["pattern"])
            elif tool_name == "read_file":
                return self._tool_read_file(tool_input["file_path"])
            elif tool_name == "find_references":
                return self._tool_find_references(tool_input["symbol"])
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as exc:
            logger.warning(f"Tool {tool_name} failed: {exc}")
            return f"Tool error: {exc}"

    # ─── Agent loop ───────────────────────────────────────────────────────────

    def run(
        self,
        question: str,
        max_iterations: int = MAX_ITERATIONS,
    ) -> AgentResponse:
        """
        Run the agentic RAG loop until the LLM produces a final answer.

        The loop:
          1. Send messages to Claude with tool definitions
          2. If stop_reason == "tool_use" → execute tools → append results → goto 1
          3. If stop_reason == "end_turn"  → extract final text answer → done
          4. If max_iterations reached     → force a "best effort" answer

        Args:
            question:       User's question about the codebase.
            max_iterations: Hard cap on tool-call loops (prevents runaway costs).

        Returns:
            AgentResponse with the final answer and telemetry.
        """
        messages: list[dict] = [{"role": "user", "content": question}]
        all_tool_calls: list[dict] = []
        all_chunks: list[RetrievedChunk] = []
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            logger.info(f"Agent iteration {iteration}/{max_iterations}")

            response = self._client.messages.create(
                model=self.settings.llm_model,
                max_tokens=2048,
                system=_AGENT_SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                messages=messages,
            )

            # Append the assistant's response to the conversation
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                # Claude is done — extract the final text
                final_text = "".join(
                    block.text
                    for block in response.content
                    if hasattr(block, "text")
                )
                return AgentResponse(
                    answer=final_text,
                    tool_calls=all_tool_calls,
                    iterations=iteration,
                    sources=all_chunks,
                )

            if response.stop_reason == "tool_use":
                # Execute all tool calls in this response
                tool_results: list[dict] = []

                for block in response.content:
                    if block.type != "tool_use":
                        continue

                    tool_name = block.name
                    tool_input = block.input
                    tool_use_id = block.id

                    # Track the call
                    all_tool_calls.append({
                        "tool": tool_name,
                        "input": tool_input,
                        "iteration": iteration,
                    })

                    # Execute and collect result
                    result_text = self._execute_tool(tool_name, tool_input)

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": result_text,
                    })

                # Append all tool results as a single user message
                messages.append({"role": "user", "content": tool_results})

            else:
                # Unexpected stop reason
                logger.warning(f"Unexpected stop_reason: {response.stop_reason}")
                break

        # Hit max_iterations — extract whatever text Claude has so far
        logger.warning(f"Agent hit max_iterations ({max_iterations})")
        final_text = "".join(
            block.text
            for block in (response.content if 'response' in dir() else [])
            if hasattr(block, "text")
        ) or "I reached the maximum number of tool calls without a complete answer. Please refine your question."

        return AgentResponse(
            answer=final_text,
            tool_calls=all_tool_calls,
            iterations=iteration,
            sources=all_chunks,
        )
