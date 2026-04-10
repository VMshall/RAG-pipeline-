# src/retrieval/hybrid_retriever.py  (v2 — corrected RRF wiring)
#
# WHY:  The original implementation used MD5 content hashes as surrogate IDs on
#       the vector side while BM25 used real DocumentBuilder doc_ids.  Those two
#       ID spaces never intersected, so RRF could only see vector-only hits —
#       BM25-only hits were silently dropped.
#
#       The fix: ChromaVectorStore.similarity_search_with_ids() now exposes the
#       real ChromaDB primary key (sha256(path+content)[:32]) which is the SAME
#       key that BM25Store.build() receives from the indexer.  Both sides now
#       operate in a shared ID space, so RRF can correctly merge them.
#
# WHAT: HybridRetriever.retrieve():
#         1. Vector search  → [(doc_id, content, meta, score), ...]
#         2. BM25 search    → [(doc_id, bm25_score), ...]
#         3. RRF fusion     → {doc_id: rrf_score, ...}   (shared key space)
#         4. For each fused doc_id:
#              a) content from vector results (preferred — already hydrated)
#              b) content from bm25_store.get_content() (BM25-only hits)
#         5. Build RetrievedChunk list → ready for CrossEncoderReranker
#
# HOW:  Reciprocal Rank Fusion (Cormack et al., 2009):
#         RRF_score(d) = Σ_i  1 / (k + rank_i(d))
#       k=60 is the empirically validated smoothing constant from the paper.
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

from loguru import logger

from src.retrieval.bm25_store import BM25Store
from src.retrieval.retriever import RetrievedChunk
from src.vectorstore.chroma_store import ChromaVectorStore

_RRF_K = 60  # Cormack et al. smoothing constant


def _rrf(ranked_lists: list[list[str]], k: int = _RRF_K) -> dict[str, float]:
    """
    Compute RRF scores for all doc_ids appearing in any ranked list.

    WHY:  Pure dict comprehension — O(N) total, no sorting inside.
    HOW:  Each ranked list contributes 1/(k + rank) to the doc's score.
          A doc present in both lists gets contributions from each → rises.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank_zero, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_zero + 1)
    return scores


class HybridRetriever:
    """
    Fuses ChromaDB vector search and BM25 lexical search via RRF.

    Returns list[RetrievedChunk] — drop-in compatible with CodeRetriever.

    Constructor args:
        vector_store:  ChromaVectorStore (already holds embedding model).
        bm25_store:    BM25Store built from the same doc_ids as ChromaDB.
        top_k:         Final result count after fusion.
        candidate_k:   How many candidates to fetch from EACH source.
                       Set to max(50, top_k * 10) for good recall coverage.
    """

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        bm25_store: BM25Store,
        top_k: int = 5,
        candidate_k: int = 50,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.top_k = top_k
        self.candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        language_filter: Optional[str] = None,
        expand_for_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        """
        Hybrid BM25 + vector search → RRF fusion → RetrievedChunk list.

        Args:
            query:               The user's search query.
            language_filter:     ChromaDB `where` filter applied to vector leg only.
                                 BM25 searches full corpus and relies on the vector
                                 leg metadata for language-aware post-filtering.
            expand_for_reranker: If True, return top_k * 3 results so the
                                 cross-encoder reranker has enough candidates.

        Returns:
            RetrievedChunk list, sorted by RRF score descending.
        """
        where = {"language": language_filter} if language_filter else None
        return_k = self.top_k * 3 if expand_for_reranker else self.top_k

        # ── Leg 1: Vector search (semantic) ───────────────────────────────────
        # similarity_search_with_ids() exposes the real ChromaDB primary key
        # so both legs operate in the same ID space.
        vector_results = self.vector_store.similarity_search_with_ids(
            query=query,
            k=self.candidate_k,
            where=where,
        )
        # Build: doc_id → (content, metadata, score)  and  ordered ID list
        vector_map: dict[str, tuple[str, dict, float]] = {
            doc_id: (content, meta, score)
            for doc_id, content, meta, score in vector_results
        }
        vector_ids: list[str] = [r[0] for r in vector_results]
        logger.debug(f"Vector leg: {len(vector_ids)} candidates")

        # ── Leg 2: BM25 search (lexical) ──────────────────────────────────────
        bm25_results = self.bm25_store.search(query, k=self.candidate_k)
        bm25_ids: list[str] = [doc_id for doc_id, _ in bm25_results]
        logger.debug(f"BM25 leg: {len(bm25_ids)} candidates")

        # ── RRF fusion ────────────────────────────────────────────────────────
        # Both legs now share the same ID namespace — RRF merges correctly.
        rrf_scores = _rrf([vector_ids, bm25_ids])

        # ── Hydrate results ───────────────────────────────────────────────────
        chunks: list[RetrievedChunk] = []
        seen: set[str] = set()

        for doc_id, rrf_score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            if doc_id in seen:
                continue
            seen.add(doc_id)

            if doc_id in vector_map:
                # Vector hit: content and metadata already hydrated
                content, meta, _ = vector_map[doc_id]
            else:
                # BM25-only hit: recover content from BM25 store's content map.
                # WHY:  BM25 sometimes surfaces a doc that vector search ranked
                #       below the candidate_k cutoff.  We still want to include it
                #       because it matched an exact identifier (e.g. ERR_NOT_FOUND).
                content = self.bm25_store.get_content(doc_id)
                if content is None:
                    continue  # Stale BM25 entry — skip
                meta = {}    # No metadata available for BM25-only hits

            chunks.append(RetrievedChunk(
                content=content,
                file_path=meta.get("file_path", "unknown"),
                file_name=meta.get("file_name", "unknown"),
                language=meta.get("language", "Unknown"),
                chunk_index=meta.get("chunk_index", 0),
                total_chunks=meta.get("total_chunks", 1),
                relevance_score=round(rrf_score, 4),
            ))

            if len(chunks) >= return_k:
                break

        logger.info(
            f"Hybrid RRF: {len(chunks)} results "
            f"({len(vector_ids)} vector + {len(bm25_ids)} BM25 → fused)"
        )
        return chunks
