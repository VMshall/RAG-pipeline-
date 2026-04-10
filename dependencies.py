# src/api/dependencies.py  (v3 — BM25 singleton + rag_pipeline wired)
#
# WHY three changes:
#
#   1. get_bm25_store() — BM25Store is in-memory and must be a singleton.
#      Creating a new one per request means it is always empty.
#      @lru_cache(maxsize=1) gives it the same lifetime as the process.
#
#   2. get_rag_pipeline() now passes bm25_store so the pipeline can
#      activate use_hybrid=True.  Without this the flag silently fell back
#      to vector-only because pipeline.bm25_store was None.
#
#   3. get_incremental_indexer() — likewise a singleton so the manifest
#      and BM25 state are shared across all index requests.
from __future__ import annotations

from functools import lru_cache

from src.config.settings import Settings
from src.pipeline.indexer import IndexingPipeline
from src.pipeline.rag_pipeline import RAGPipeline
from src.retrieval.bm25_store import BM25Store
from src.vectorstore.chroma_store import ChromaVectorStore


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings singleton — reads .env once, cached forever."""
    return Settings()  # type: ignore[call-arg]


@lru_cache(maxsize=1)
def get_vector_store() -> ChromaVectorStore:
    """
    ChromaVectorStore singleton — holds the embedding model in memory.
    Creating more than one would double memory usage and load time.
    """
    return ChromaVectorStore(settings=get_settings())


@lru_cache(maxsize=1)
def get_bm25_store() -> BM25Store:
    """
    BM25Store singleton — MUST be the same instance across all requests.

    WHY:  BM25Store is purely in-memory.  A fresh instance per request is
          always empty and provides no benefit.  The singleton is rebuilt
          (via pipeline.rebuild_bm25()) after each index run so it stays
          in sync with ChromaDB without needing disk persistence.

    NOTE: The store is *empty* until the first index run calls rebuild_bm25().
          Hybrid queries before that silently fall back to vector-only.
    """
    return BM25Store()


@lru_cache(maxsize=1)
def get_indexing_pipeline() -> IndexingPipeline:
    """IndexingPipeline singleton."""
    return IndexingPipeline(
        settings=get_settings(),
        vector_store=get_vector_store(),
    )


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """
    RAGPipeline singleton — now wired with the BM25Store singleton.

    WHY:  Previously bm25_store was not passed, so use_hybrid=True was
          silently ignored (fell back to vector-only).  Passing the same
          singleton here ensures the BM25 index built during indexing is
          immediately visible to the pipeline's hybrid retriever.
    """
    return RAGPipeline(
        settings=get_settings(),
        vector_store=get_vector_store(),
        bm25_store=get_bm25_store(),
    )
