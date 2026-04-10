# src/retrieval/reranker.py
#
# WHY:  Embedding-based retrieval (bi-encoder) is fast but imprecise —
#       it embeds query and document independently, so fine-grained
#       query-document interactions are lost.
#
#       A Cross-Encoder reads the query and each candidate document *together*,
#       computing a joint attention score.  This is ~10× more accurate for
#       relevance ranking but too slow to run over the entire corpus —
#       so we run it only on the top-50 candidates from hybrid retrieval.
#
#       This two-stage design (bi-encoder candidate selection + cross-encoder
#       reranking) is the industry standard used by Cohere Rerank, Jina AI,
#       and Elasticsearch's learning-to-rank pipeline.
#
# WHAT: CrossEncoderReranker:
#         • Loads a sentence-transformers CrossEncoder model (local, no API key)
#         • Accepts (query, list[candidates]) → returns candidates re-sorted
#         • The default model is `cross-encoder/ms-marco-MiniLM-L-6-v2`,
#           trained on MS MARCO passage retrieval (generalises well to code)
#
# HOW:  CrossEncoder.predict([(query, doc1), (query, doc2), ...])
#       returns a list of raw logit scores.  Higher = more relevant.
#       We normalise with sigmoid so scores are in (0, 1) for interpretability.
#       Batch prediction is used so the GPU/CPU is utilised efficiently.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from loguru import logger
from sentence_transformers import CrossEncoder

from src.retrieval.retriever import RetrievedChunk

# Default model: 22MB, fast on CPU, competitive accuracy on code retrieval
DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _sigmoid(x: float) -> float:
    """Map raw logit to (0, 1) probability."""
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class RankedChunk:
    """A RetrievedChunk with its cross-encoder relevance score."""

    chunk: RetrievedChunk
    rerank_score: float  # Sigmoid-normalised cross-encoder score in (0, 1)

    @property
    def content(self) -> str:
        return self.chunk.content

    @property
    def file_path(self) -> str:
        return self.chunk.file_path


class CrossEncoderReranker:
    """
    Two-stage retrieval: fetch broad candidates → rerank with cross-encoder.

    Usage:
        reranker = CrossEncoderReranker()
        reranked = reranker.rerank(query="retry logic", chunks=top_50_chunks, top_k=5)
        # reranked is a list of RankedChunk, sorted by rerank_score desc
    """

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        logger.info(f"Loading cross-encoder model: {model_name}")
        # CrossEncoder is a thin wrapper over a BERT-style classification head
        # It expects (sentence_A, sentence_B) pairs as input
        self._model = CrossEncoder(model_name, device=device)
        self._batch_size = batch_size
        logger.info("Cross-encoder ready.")

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: Optional[int] = None,
    ) -> list[RankedChunk]:
        """
        Rerank *chunks* by cross-encoder relevance to *query*.

        Args:
            query:  The user's search query.
            chunks: Candidate chunks (typically top-50 from hybrid retrieval).
            top_k:  If set, return only the top_k results.
                    If None, return all chunks re-sorted.

        Returns:
            List of RankedChunk sorted by rerank_score descending.
        """
        if not chunks:
            return []

        # Build (query, document) pairs for the cross-encoder
        # The model scores each pair jointly — unlike bi-encoders
        pairs = [(query, chunk.content) for chunk in chunks]

        logger.debug(
            f"Cross-encoder scoring {len(pairs)} pairs "
            f"(batch_size={self._batch_size}) …"
        )

        # predict() returns raw logits (unbounded floats)
        # show_progress_bar=False keeps logs clean in API context
        raw_scores: list[float] = self._model.predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
        ).tolist()

        # Convert to RankedChunk objects with normalised scores
        ranked: list[RankedChunk] = [
            RankedChunk(chunk=chunk, rerank_score=_sigmoid(score))
            for chunk, score in zip(chunks, raw_scores)
        ]

        # Sort by rerank_score descending (highest relevance first)
        ranked.sort(key=lambda r: r.rerank_score, reverse=True)

        if top_k is not None:
            ranked = ranked[:top_k]

        logger.info(
            f"Reranked {len(chunks)} → returned {len(ranked)} chunks. "
            f"Top score: {ranked[0].rerank_score:.3f}" if ranked else ""
        )
        return ranked

    def rerank_and_unwrap(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """
        Convenience method: rerank and return plain RetrievedChunk objects.

        Updates each chunk's relevance_score with the cross-encoder score
        before returning, so the rest of the pipeline sees accurate scores.
        """
        ranked = self.rerank(query, chunks, top_k=top_k)
        result: list[RetrievedChunk] = []
        for r in ranked:
            # Mutate a copy so we don't touch the original
            chunk = RetrievedChunk(
                content=r.chunk.content,
                file_path=r.chunk.file_path,
                file_name=r.chunk.file_name,
                language=r.chunk.language,
                chunk_index=r.chunk.chunk_index,
                total_chunks=r.chunk.total_chunks,
                relevance_score=round(r.rerank_score, 4),
            )
            result.append(chunk)
        return result
