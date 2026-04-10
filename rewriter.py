# src/query/rewriter.py
#
# WHY:  Users ask lazy or ambiguous queries: "fix the login bug",
#       "why is it slow", "what does parse do".  These queries retrieve
#       poorly because they don't contain the vocabulary of the actual code.
#
#       Query rewriting uses a fast LLM call to:
#         1. Expand vague intent into specific technical terms
#         2. Generate multiple alternative phrasings for the same question
#            (multi-query) so we search with several vectors in parallel
#         3. Return 3 queries → run all 3 → union the results → better recall
#
#       This is the same approach used by LangChain's MultiQueryRetriever
#       and by Cohere's search products.
#
# WHAT: QueryRewriter:
#         • rewrite(query) → list[str] of expanded/alternative queries
#         • The first item is always the original (or slightly improved) query
#         • Additional items are alternative formulations
#
# HOW:  We ask Claude to output exactly 3 lines, each being a standalone
#       search query.  We parse by splitting on newlines.
#       We use the fast Haiku model to keep latency < 500ms.

from __future__ import annotations

import anthropic
from loguru import logger

from src.config.settings import Settings

_REWRITE_PROMPT = """\
You are a search-query expert for code retrieval systems.

Given a user's question about a codebase, output exactly 3 alternative search queries.
Each query should target the same information but with different vocabulary, specificity,
or framing.  One query should be more specific/technical, one more general.

Rules:
- Output ONLY 3 lines — one query per line
- No numbering, no bullets, no explanation
- Each query should be standalone and self-contained
- Use programming terminology that would appear in actual source code

User question: {query}"""


class QueryRewriter:
    """
    Expands a user query into multiple alternative search queries.

    Running retrieval with N queries and unioning results significantly
    improves recall for vague or ambiguous questions.

    Usage:
        rewriter = QueryRewriter(settings)
        queries = rewriter.rewrite("how does login work?")
        # → ["authentication flow in login endpoint",
        #    "session creation after user verification",
        #    "login function password check"]
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def rewrite(self, query: str, n: int = 3) -> list[str]:
        """
        Generate alternative search queries for *query*.

        Args:
            query: Original user question.
            n:     Desired number of output queries (including the original).

        Returns:
            List of query strings.  Always includes the original query.
            Falls back to [query] on LLM failure.
        """
        try:
            response = self._client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=200,
                messages=[{
                    "role": "user",
                    "content": _REWRITE_PROMPT.format(query=query),
                }],
            )
            raw = response.content[0].text.strip()
            lines = [line.strip() for line in raw.split("\n") if line.strip()]

            # Always include the original as the first query
            queries = [query] + [line for line in lines if line != query]
            queries = list(dict.fromkeys(queries))  # Deduplicate while preserving order
            result = queries[:n]

            logger.debug(f"Rewrote query into {len(result)} variants: {result}")
            return result

        except Exception as exc:
            logger.warning(f"Query rewrite failed: {exc} — using original query")
            return [query]
