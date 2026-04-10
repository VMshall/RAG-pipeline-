# src/retrieval/hyde.py
#
# WHY:  Standard RAG embeds the user's query and searches for similar chunks.
#       But user queries are short, vague, and in a different "style" than code.
#       "How does the retry work?" has very different embedding geometry from
#       a chunk of Python that implements retry logic.
#
#       HyDE (Gao et al., 2022) solves this by:
#         1. Generating a fake but plausible code snippet that would answer
#            the query — using an LLM
#         2. Embedding the *fake snippet* instead of the query
#         3. Searching ChromaDB with that embedding
#
#       The fake snippet is in the same embedding space as real code, so the
#       vector similarity is dramatically more accurate.  Even if the generated
#       snippet is wrong, its embedding pattern is far closer to real code than
#       a natural-language question's embedding is.
#
# WHAT: HyDERetriever wraps ChromaVectorStore and:
#         • Calls Claude to generate a hypothetical code snippet
#         • Uses that snippet as the search query to ChromaDB
#         • Falls back to the original query if generation fails
#
# HOW:  We use a cheap, fast prompt (max_tokens=256) to generate the
#       hypothetical snippet — speed matters here since this adds latency
#       before retrieval even begins.

from __future__ import annotations

from typing import Optional

import anthropic
from loguru import logger

from src.config.settings import Settings
from src.retrieval.retriever import RetrievedChunk
from src.vectorstore.chroma_store import ChromaVectorStore

_HYDE_SYSTEM_PROMPT = """\
You are a code generator.  Given a user's question about code,
generate a SHORT (≤20 lines) plausible code snippet that WOULD answer the question.
The snippet should look like real source code from a production codebase.
Output ONLY the code — no explanation, no markdown fences, no comments.
If the question is language-agnostic, default to Python."""


class HyDERetriever:
    """
    Hypothetical Document Embedding retriever for superior code search.

    Instead of embedding the user query directly, we first hallucinate
    a plausible code answer and embed *that* — putting the query in the
    same vector space as real code.

    Usage:
        hyde = HyDERetriever(settings, vector_store)
        chunks = hyde.retrieve("How does the retry decorator work?")
    """

    def __init__(
        self,
        settings: Settings,
        vector_store: ChromaVectorStore,
        top_k: int = 5,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.top_k = top_k
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    # ─── Private helpers ──────────────────────────────────────────────────────

    def _generate_hypothesis(self, query: str) -> str:
        """
        Ask Claude to generate a short hypothetical code snippet.

        Uses claude-haiku or the configured model with low max_tokens
        to keep latency minimal (~0.5–1 s).

        Returns:
            A code snippet string, or the original query on failure.
        """
        try:
            response = self._client.messages.create(
                model="claude-haiku-4-5-20251001",   # Fast + cheap for this subtask
                max_tokens=256,
                system=_HYDE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": query}],
            )
            hypothesis = response.content[0].text.strip()
            logger.debug(
                f"HyDE hypothesis ({len(hypothesis)} chars): "
                f"{hypothesis[:60].replace(chr(10), ' ')} …"
            )
            return hypothesis
        except Exception as exc:
            logger.warning(f"HyDE generation failed, falling back to raw query: {exc}")
            return query

    # ─── Public API ───────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        language_filter: Optional[str] = None,
        use_mmr: bool = False,
    ) -> list[RetrievedChunk]:
        """
        HyDE retrieval: generate hypothesis → embed → search.

        Args:
            query:           Original user question.
            language_filter: Restrict to files of this language.
            use_mmr:         Use MMR on the hypothetical embedding query.

        Returns:
            List of RetrievedChunk from ChromaDB, sorted by relevance.
        """
        # Step 1: Generate a plausible code snippet for the query
        hypothesis = self._generate_hypothesis(query)

        # Step 2: Search using the hypothesis as the query text
        # The embedding of the hypothesis is much closer to real code
        # than the embedding of the natural-language question.
        where = {"language": language_filter} if language_filter else None

        if use_mmr:
            raw_results = self.vector_store.mmr_search(
                query=hypothesis,
                k=self.top_k,
                fetch_k=self.top_k * 4,
            )
            return [
                RetrievedChunk(
                    content=content,
                    file_path=meta.get("file_path", "unknown"),
                    file_name=meta.get("file_name", "unknown"),
                    language=meta.get("language", "Unknown"),
                    chunk_index=meta.get("chunk_index", 0),
                    total_chunks=meta.get("total_chunks", 1),
                    relevance_score=1.0,
                )
                for content, meta in raw_results
            ]
        else:
            raw_results = self.vector_store.similarity_search(
                query=hypothesis,
                k=self.top_k,
                where=where,
            )
            return [
                RetrievedChunk(
                    content=content,
                    file_path=meta.get("file_path", "unknown"),
                    file_name=meta.get("file_name", "unknown"),
                    language=meta.get("language", "Unknown"),
                    chunk_index=meta.get("chunk_index", 0),
                    total_chunks=meta.get("total_chunks", 1),
                    relevance_score=round(score, 4),
                )
                for content, meta, score in raw_results
            ]
