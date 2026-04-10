<<<<<<< HEAD
# src/pipeline/rag_pipeline.py  (v3 — hybrid + agent fallback fully wired)
#
# WHY three things were missing and why they matter:
#
#   1. HYBRID SEARCH: The pipeline accepted only ChromaVectorStore and used
#      CodeRetriever (vector-only). BM25Store and HybridRetriever existed in
#      their own files but were never plumbed in.  This meant exact identifiers
#      like `ERR_INSUFFICIENT_FUNDS` or `parseASTNode` could silently fail
#      retrieval even when those exact strings were in the corpus.
#
#   2. AGENT FALLBACK: CodeAgent existed but the pipeline always went straight
#      to generation even when the top retrieved chunk had a 0.1 relevance
#      score.  The LLM then hallucinated an answer from insufficient context.
#      A confidence gate routes low-confidence retrievals to the agent, which
#      can issue follow-up tool calls to find the missing context.
#
#   3. QUERY_STREAM with hybrid: query_stream() was only wired to the vector
#      retriever.  It now respects use_hybrid as well.
#
# HOW the wiring works:
#   • bm25_store is an optional constructor arg.  If None, use_hybrid silently
#     degrades to vector-only (never hard-fails).
#   • HybridRetriever is created lazily on first hybrid call.
#   • After Phase 2 retrieval, we check top_chunk_score against
#     agent_confidence_threshold.  Below the threshold + use_agent_fallback
#     → we call CodeAgent.run(), which uses tool calls to dig deeper.
#   • The agent result is wrapped in RAGResponse so all callers stay uniform.
=======
# src/pipeline/rag_pipeline.py  (v2)
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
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
<<<<<<< HEAD
from src.retrieval.bm25_store import BM25Store
from src.retrieval.hyde import HyDERetriever
from src.retrieval.hybrid_retriever import HybridRetriever
=======
from src.retrieval.hyde import HyDERetriever
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import CodeRetriever, RetrievedChunk
from src.vectorstore.chroma_store import ChromaVectorStore

<<<<<<< HEAD
# When top_chunk_score falls below this value and use_agent_fallback=True,
# the pipeline defers to CodeAgent instead of generating from weak context.
# 0.35 means "less than 35% cosine similarity" — reliably indicates the
# vector index doesn't contain a good answer to this specific question.
_DEFAULT_CONFIDENCE_THRESHOLD = 0.35

=======
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b

@dataclass
class RAGResponse:
    """
<<<<<<< HEAD
    Uniform response object for both standard pipeline and agent fallback.

    WHY: All callers (API routers, CLI, tests) receive the same shape
    regardless of which internal path produced the answer.
=======
    Complete answer to a user query with full telemetry.

    WHY: Bundling the trace with the response lets the API expose
    trace_id for feedback correlation without a second lookup.
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
    """
    answer: str
    sources: list[RetrievedChunk]
    query: str
    trace: QueryTrace
<<<<<<< HEAD
    via_agent: bool = False  # True when agent fallback was invoked
=======
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b

    @property
    def source_files(self) -> list[str]:
        seen: set[str] = set()
<<<<<<< HEAD
        return [
            chunk.file_path
            for chunk in self.sources
            if not (chunk.file_path in seen or seen.add(chunk.file_path))  # type: ignore[func-returns-value]
        ]
=======
        files: list[str] = []
        for chunk in self.sources:
            if chunk.file_path not in seen:
                seen.add(chunk.file_path)
                files.append(chunk.file_path)
        return files
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b


class RAGPipeline:
    """
<<<<<<< HEAD
    Full RAG pipeline — query rewriting, self-querying, hybrid search,
    HyDE, cross-encoder reranking, RBAC, agent fallback, observability.

    Constructor args:
        settings:      Application config (model names, top_k, etc.).
        vector_store:  Always required — the ChromaDB + embedding model.
        bm25_store:    Optional.  When provided, use_hybrid=True activates
                       BM25 + vector RRF fusion.  When None, use_hybrid
                       silently falls back to vector-only.
        tracer:        JSONL trace writer.  Defaults to logs/traces.jsonl.
        reranker:      Optional pre-built CrossEncoderReranker.  Lazy-loaded
                       on first use if not provided.
=======
    Full RAG pipeline v2 — integrating query rewriting, self-querying,
    HyDE, cross-encoder reranking, RBAC filtering, and observability.

    WHY: A single class that wires all enhancements together while
    keeping each enhancement individually togglable per-request.
    This enables A/B testing and latency tradeoffs.

    HOW: Advanced components are initialised lazily (on first use)
    so startup is fast even when all features are enabled.
    Feature failures are caught and logged — the pipeline always
    returns an answer, even if some enhancement failed.
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
    """

    def __init__(
        self,
        settings: Settings,
        vector_store: ChromaVectorStore,
<<<<<<< HEAD
        bm25_store: Optional[BM25Store] = None,
=======
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
        tracer: Optional[Tracer] = None,
        reranker: Optional[CrossEncoderReranker] = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
<<<<<<< HEAD
        self.bm25_store = bm25_store
        self.tracer = tracer or Tracer()

        # Core — always initialised at startup
        self.retriever = CodeRetriever(vector_store, top_k=settings.top_k)
        self.generator = CodeGenerator(settings)

        # Advanced — lazy-loaded on first use to keep startup fast
=======
        self.tracer = tracer or Tracer()

        # Core components — always ready
        self.retriever = CodeRetriever(vector_store, top_k=settings.top_k)
        self.generator = CodeGenerator(settings)

        # Advanced components — lazy-loaded on first use
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
        self._rewriter: Optional[QueryRewriter] = None
        self._self_query: Optional[SelfQueryExtractor] = None
        self._hyde: Optional[HyDERetriever] = None
        self._reranker: Optional[CrossEncoderReranker] = reranker
<<<<<<< HEAD
        self._hybrid: Optional[HybridRetriever] = None
=======
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b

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

<<<<<<< HEAD
    def _get_hybrid(self) -> Optional[HybridRetriever]:
        """
        Return HybridRetriever if bm25_store is available, else None.

        WHY: Returning None (rather than raising) lets callers degrade
        gracefully to vector-only when BM25 hasn't been built yet.
        """
        if self.bm25_store is None:
            return None
        if self._hybrid is None:
            self._hybrid = HybridRetriever(
                vector_store=self.vector_store,
                bm25_store=self.bm25_store,
                top_k=self.settings.top_k,
                candidate_k=max(50, self.settings.top_k * 10),
            )
        return self._hybrid

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _retrieve(
        self,
        queries: list[str],
        effective_filter: Optional[str],
        use_mmr: bool,
        use_hyde: bool,
        use_hybrid: bool,
    ) -> list[RetrievedChunk]:
        """
        Run retrieval across all query variants and deduplicate.

        WHY: Extracted so both query() and query_stream() share identical
        retrieval logic with no copy-paste drift.
        """
        all_chunks: list[RetrievedChunk] = []

        if use_hyde:
            try:
                all_chunks = self._get_hyde().retrieve(
                    queries[0], language_filter=effective_filter
                )
                return all_chunks  # HyDE already deduplicates internally
            except Exception as exc:
                logger.warning(f"HyDE failed, falling through to hybrid/vector: {exc}")

        if use_hybrid:
            hybrid = self._get_hybrid()
            if hybrid is not None:
                # expand_for_reranker=True returns top_k*3 candidates so the
                # cross-encoder has a wide pool to choose from.
                all_chunks = hybrid.retrieve(
                    query=queries[0],
                    language_filter=effective_filter,
                    expand_for_reranker=True,
                )
                # For multi-query expansion, run remaining queries and merge
                seen: set[str] = {f"{c.file_path}:{c.chunk_index}" for c in all_chunks}
                for q in queries[1:]:
                    for chunk in hybrid.retrieve(q, language_filter=effective_filter):
                        key = f"{chunk.file_path}:{chunk.chunk_index}"
                        if key not in seen:
                            seen.add(key)
                            all_chunks.append(chunk)
                return all_chunks
            else:
                logger.warning(
                    "use_hybrid=True but BM25 store is not built yet — "
                    "falling back to vector-only. Call rebuild_bm25() after indexing."
                )

        # Standard vector retrieval (MMR or similarity) across all query variants
        seen_standard: set[str] = set()
        for q in queries:
            for chunk in self.retriever.retrieve(
                query=q, language_filter=effective_filter, use_mmr=use_mmr
            ):
                key = f"{chunk.file_path}:{chunk.chunk_index}"
                if key not in seen_standard:
                    seen_standard.add(key)
                    all_chunks.append(chunk)
        return all_chunks

    def rebuild_bm25(self) -> int:
        """
        Rebuild the BM25 index from the current ChromaDB corpus.

        WHY: Must be called after every index run so BM25 stays in sync.
             IncrementalIndexer calls this automatically.  Also useful for
             the first-boot case where the index already exists from a
             previous run but BM25 is empty (in-memory, not persistent).

        Returns:
            Number of documents indexed into BM25.
        """
        if self.bm25_store is None:
            logger.warning("rebuild_bm25() called but no BM25Store is attached.")
            return 0

        entries = self.vector_store.get_all_documents()
        if not entries:
            logger.warning("ChromaDB is empty — BM25 rebuild skipped.")
            return 0

        ids, texts = zip(*entries)
        self.bm25_store.build(list(ids), list(texts))
        # Invalidate the cached HybridRetriever so it picks up the new index
        self._hybrid = None
        logger.info(f"BM25 rebuilt: {len(ids)} documents.")
        return len(ids)

=======
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
    # ── Public API ────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
<<<<<<< HEAD
        # --- Retrieval mode flags ---
        language_filter: Optional[str] = None,
        use_mmr: bool = True,
        use_hybrid: bool = False,           # BM25 + vector RRF fusion
        use_query_rewriting: bool = False,  # +~500ms, expands vague queries
        use_self_querying: bool = True,     # +~300ms, auto metadata filters
        use_hyde: bool = False,             # +~800ms, hypothetical doc embed
        use_reranking: bool = False,        # +~1000ms, cross-encoder precision
        # --- Agent fallback ---
        use_agent_fallback: bool = False,
        agent_confidence_threshold: float = _DEFAULT_CONFIDENCE_THRESHOLD,
        # --- Identity ---
        user: Optional[UserContext] = None,
    ) -> RAGResponse:
        """
        Answer *question* using the full v3 RAG pipeline.

        Flag interactions:
          use_hybrid=True  requires bm25_store to be built after indexing.
                           If BM25 is empty, silently falls back to vector-only.
          use_agent_fallback=True  routes to CodeAgent when
                           top_chunk_score < agent_confidence_threshold.
                           The agent issues multiple tool calls to dig deeper.
          use_reranking + use_hybrid = recommended production combo:
                           hybrid gives diverse candidates, reranker narrows to best.
=======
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
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
        """
        start = time.perf_counter()
        trace = QueryTrace(
            query=question,
            model=self.settings.llm_model,
            user_id=user.user_id if user else None,
<<<<<<< HEAD
            retrieval_mode=(
                "hybrid" if use_hybrid else "hyde" if use_hyde else "standard"
            ),
=======
            retrieval_mode="hyde" if use_hyde else "standard",
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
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
<<<<<<< HEAD
                logger.warning(f"Self-querying skipped: {exc}")
=======
                logger.warning(f"Self-querying failed (non-critical): {exc}")
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b

        if use_query_rewriting:
            try:
                queries = self._get_rewriter().rewrite(question)
                trace.rewritten_queries = queries
            except Exception as exc:
<<<<<<< HEAD
                logger.warning(f"Query rewriting skipped: {exc}")
=======
                logger.warning(f"Query rewriting failed (non-critical): {exc}")
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b

        trace.latency_ms["query_processing"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Phase 2: Retrieval ─────────────────────────────────────────────────
        t = time.perf_counter()
<<<<<<< HEAD
        all_chunks = self._retrieve(
            queries=queries,
            effective_filter=effective_filter,
            use_mmr=use_mmr,
            use_hyde=use_hyde,
            use_hybrid=use_hybrid,
        )
=======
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

>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
        trace.latency_ms["retrieval"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Phase 3: Reranking ─────────────────────────────────────────────────
        if use_reranking and all_chunks:
            t = time.perf_counter()
            try:
                all_chunks = self._get_reranker().rerank_and_unwrap(
                    query=question, chunks=all_chunks, top_k=self.settings.top_k
                )
            except Exception as exc:
<<<<<<< HEAD
                logger.warning(f"Reranking skipped: {exc}")
=======
                logger.warning(f"Reranking failed (non-critical): {exc}")
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
                all_chunks = all_chunks[: self.settings.top_k]
            trace.latency_ms["reranking"] = round((time.perf_counter() - t) * 1000, 1)
        else:
            all_chunks = all_chunks[: self.settings.top_k]

<<<<<<< HEAD
        # ── Phase 4: RBAC filtering ────────────────────────────────────────────
        all_chunks = RBACFilter.filter(all_chunks, effective_user)

        # ── Phase 5: Agent fallback (confidence gate) ──────────────────────────
        top_score = all_chunks[0].relevance_score if all_chunks else 0.0
        via_agent = False

        if use_agent_fallback and top_score < agent_confidence_threshold:
            logger.info(
                f"Top chunk score {top_score:.3f} < threshold {agent_confidence_threshold} "
                "— deferring to CodeAgent for multi-hop retrieval."
            )
            t = time.perf_counter()
            try:
                from src.pipeline.agent import CodeAgent
                agent = CodeAgent(self.settings, self.vector_store)
                agent_result = agent.run(question, max_iterations=6)
                answer = agent_result.answer
                all_chunks = agent_result.sources or all_chunks
                via_agent = True
            except Exception as exc:
                logger.warning(f"Agent fallback failed, generating from weak context: {exc}")
                answer = self.generator.generate(question, all_chunks)
            trace.latency_ms["agent_fallback"] = round((time.perf_counter() - t) * 1000, 1)
        else:
            # ── Phase 6: Generation ────────────────────────────────────────────
            t = time.perf_counter()
            answer = self.generator.generate(question, all_chunks)
            trace.latency_ms["generation"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Finalise trace ─────────────────────────────────────────────────────
        trace.total_latency_ms = round((time.perf_counter() - start) * 1000, 1)
        trace.answer_length_chars = len(answer)
        trace.top_chunk_score = top_score
=======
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
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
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
<<<<<<< HEAD
            f"RAG v3 {'(agent)' if via_agent else ''} "
            f"{trace.total_latency_ms}ms | phases: {trace.latency_ms}"
        )
        return RAGResponse(
            answer=answer, sources=all_chunks,
            query=question, trace=trace, via_agent=via_agent,
        )
=======
            f"RAG v2 complete in {trace.total_latency_ms}ms | "
            f"phases: {trace.latency_ms}"
        )
        return RAGResponse(answer=answer, sources=all_chunks, query=question, trace=trace)
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b

    def query_stream(
        self,
        question: str,
        language_filter: Optional[str] = None,
        use_mmr: bool = True,
<<<<<<< HEAD
        use_hybrid: bool = False,
=======
>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
        use_hyde: bool = False,
        user: Optional[UserContext] = None,
    ) -> tuple[Iterator[str], list[RetrievedChunk]]:
        """
<<<<<<< HEAD
        Streaming variant — returns (token_iterator, sources) before generation starts.

        WHY: The SSE endpoint sends a 'sources' event immediately so the UI can
             render "Searching: auth.py, retry.py …" while tokens arrive.
        HOW: Retrieval is synchronous (fast); streaming is the LLM generation only.
             use_hybrid now respected — uses HybridRetriever when available.
        """
        effective_user = user or UserContext.admin()
        chunks = self._retrieve(
            queries=[question],
            effective_filter=language_filter,
            use_mmr=use_mmr,
            use_hyde=use_hyde,
            use_hybrid=use_hybrid,
        )
=======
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

>>>>>>> a49a1c8c27aafdc06291eb03dca9b13dbb12802b
        chunks = RBACFilter.filter(chunks[: self.settings.top_k], effective_user)
        return self.generator.generate_stream(question, chunks), chunks
