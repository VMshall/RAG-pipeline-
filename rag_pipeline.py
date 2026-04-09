# src/pipeline/rag_pipeline.py  (v2)
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, Optional

from loguru import logger

from src.auth.rbac import RBACFilter, UserContext
from src.config.settings import Settings
from src.generation.generator import CodeGenerator
from src.observability.tracer import QueryTrace, RetrievedChunkTrace, Tracer
from src.query.rewriter import QueryRewriter
from src.query.self_query import SelfQueryExtractor
from src.retrieval.hyde import HyDERetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import CodeRetriever, RetrievedChunk
from src.vectorstore.chroma_store import ChromaVectorStore


@dataclass
class RAGResponse:
    """
    Complete answer to a user query with full telemetry.

    WHY: Bundling the trace with the response lets the API expose
    trace_id for feedback correlation without a second lookup.
    """
    answer: str
    sources: list[RetrievedChunk]
    query: str
    trace: QueryTrace

    @property
    def source_files(self) -> list[str]:
        seen: set[str] = set()
        files: list[str] = []
        for chunk in self.sources:
            if chunk.file_path not in seen:
                seen.add(chunk.file_path)
                files.append(chunk.file_path)
        return files


class RAGPipeline:
    """
    Full RAG pipeline v2 — integrating query rewriting, self-querying,
    HyDE, cross-encoder reranking, RBAC filtering, and observability.

    WHY: A single class that wires all enhancements together while
    keeping each enhancement individually togglable per-request.
    This enables A/B testing and latency tradeoffs.

    HOW: Advanced components are initialised lazily (on first use)
    so startup is fast even when all features are enabled.
    Feature failures are caught and logged — the pipeline always
    returns an answer, even if some enhancement failed.
    """

    def __init__(
        self,
        settings: Settings,
        vector_store: ChromaVectorStore,
        tracer: Optional[Tracer] = None,
        reranker: Optional[CrossEncoderReranker] = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.tracer = tracer or Tracer()

        # Core components — always ready
        self.retriever = CodeRetriever(vector_store, top_k=settings.top_k)
        self.generator = CodeGenerator(settings)

        # Advanced components — lazy-loaded on first use
        self._rewriter: Optional[QueryRewriter] = None
        self._self_query: Optional[SelfQueryExtractor] = None
        self._hyde: Optional[HyDERetriever] = None
        self._reranker: Optional[CrossEncoderReranker] = reranker

    # ── Lazy loaders ──────────────────────────────────────────────────────────

    def _get_rewriter(self) -> QueryRewriter:
        if self._rewriter is None:
            self._rewriter = QueryRewriter(self.settings)
        return self._rewriter

    def _get_self_query(self) -> SelfQueryExtractor:
        if self._self_query is None:
            self._self_query = SelfQueryExtractor(self.settings)
        return self._self_query

    def _get_hyde(self) -> HyDERetriever:
        if self._hyde is None:
            self._hyde = HyDERetriever(self.settings, self.vector_store, self.settings.top_k)
        return self._hyde

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    # ── Public API ────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        language_filter: Optional[str] = None,
        use_mmr: bool = True,
        use_query_rewriting: bool = False,  # +~500ms, improves vague queries
        use_self_querying: bool = True,      # +~300ms, auto metadata filters
        use_hyde: bool = False,             # +~800ms, major recall improvement
        use_reranking: bool = False,        # +~1000ms, major precision improvement
        user: Optional[UserContext] = None,
    ) -> RAGResponse:
        """
        Answer *question* using the full v2 RAG pipeline.

        WHAT: Orchestrates query processing → retrieval → reranking → RBAC → generation.
        HOW:  Each phase is timed independently for observability.
              Failures in optional phases are caught and logged — never bubble up.
        """
        start = time.perf_counter()
        trace = QueryTrace(
            query=question,
            model=self.settings.llm_model,
            user_id=user.user_id if user else None,
            retrieval_mode="hyde" if use_hyde else "standard",
            hyde_used=use_hyde,
            reranker_used=use_reranking,
        )
        effective_user = user or UserContext.admin()

        # ── Phase 1: Query processing ──────────────────────────────────────────
        t = time.perf_counter()
        queries = [question]
        effective_filter = language_filter

        if use_self_querying and not language_filter:
            try:
                filters = self._get_self_query().extract(question)
                effective_filter = filters.language
                trace.extracted_filters = {
                    "language": filters.language,
                    "directory": filters.directory,
                }
            except Exception as exc:
                logger.warning(f"Self-querying failed (non-critical): {exc}")

        if use_query_rewriting:
            try:
                queries = self._get_rewriter().rewrite(question)
                trace.rewritten_queries = queries
            except Exception as exc:
                logger.warning(f"Query rewriting failed (non-critical): {exc}")

        trace.latency_ms["query_processing"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Phase 2: Retrieval ─────────────────────────────────────────────────
        t = time.perf_counter()
        all_chunks: list[RetrievedChunk] = []

        if use_hyde:
            try:
                all_chunks = self._get_hyde().retrieve(
                    question, language_filter=effective_filter
                )
            except Exception as exc:
                logger.warning(f"HyDE failed, falling back: {exc}")
                use_hyde = False

        if not use_hyde:
            seen: set[str] = set()
            for q in queries:
                for chunk in self.retriever.retrieve(
                    query=q, language_filter=effective_filter, use_mmr=use_mmr
                ):
                    key = f"{chunk.file_path}:{chunk.chunk_index}"
                    if key not in seen:
                        seen.add(key)
                        all_chunks.append(chunk)

        trace.latency_ms["retrieval"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Phase 3: Reranking ─────────────────────────────────────────────────
        if use_reranking and all_chunks:
            t = time.perf_counter()
            try:
                all_chunks = self._get_reranker().rerank_and_unwrap(
                    query=question, chunks=all_chunks, top_k=self.settings.top_k
                )
            except Exception as exc:
                logger.warning(f"Reranking failed (non-critical): {exc}")
                all_chunks = all_chunks[: self.settings.top_k]
            trace.latency_ms["reranking"] = round((time.perf_counter() - t) * 1000, 1)
        else:
            all_chunks = all_chunks[: self.settings.top_k]

        # ── Phase 4: RBAC ──────────────────────────────────────────────────────
        all_chunks = RBACFilter.filter(all_chunks, effective_user)

        # ── Phase 5: Generation ────────────────────────────────────────────────
        t = time.perf_counter()
        answer = self.generator.generate(question, all_chunks)
        trace.latency_ms["generation"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Finalise + log trace ───────────────────────────────────────────────
        trace.total_latency_ms = round((time.perf_counter() - start) * 1000, 1)
        trace.answer_length_chars = len(answer)
        trace.top_chunk_score = all_chunks[0].relevance_score if all_chunks else 0.0
        trace.retrieved_chunks = [
            RetrievedChunkTrace(
                file_path=c.file_path,
                language=c.language,
                chunk_index=c.chunk_index,
                relevance_score=c.relevance_score,
                content_preview=c.content[:100],
            )
            for c in all_chunks
        ]
        self.tracer.log(trace)
        logger.info(
            f"RAG v2 complete in {trace.total_latency_ms}ms | "
            f"phases: {trace.latency_ms}"
        )
        return RAGResponse(answer=answer, sources=all_chunks, query=question, trace=trace)

    def query_stream(
        self,
        question: str,
        language_filter: Optional[str] = None,
        use_mmr: bool = True,
        use_hyde: bool = False,
        user: Optional[UserContext] = None,
    ) -> tuple[Iterator[str], list[RetrievedChunk]]:
        """
        Streaming variant — returns (token_iterator, sources) immediately.
        Sources are available before consuming the stream (for SSE sources event).
        """
        effective_user = user or UserContext.admin()
        if use_hyde:
            try:
                chunks = self._get_hyde().retrieve(question, language_filter=language_filter)
            except Exception:
                chunks = self.retriever.retrieve(question, language_filter=language_filter, use_mmr=use_mmr)
        else:
            chunks = self.retriever.retrieve(question, language_filter=language_filter, use_mmr=use_mmr)

        chunks = RBACFilter.filter(chunks[: self.settings.top_k], effective_user)
        return self.generator.generate_stream(question, chunks), chunks
