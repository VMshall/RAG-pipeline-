# src/retrieval/bm25_store.py
#
# WHY:  Pure vector search fails for code because identifiers like
#       `ERR_INSUFFICIENT_FUNDS` or `parseASTNode` don't embed well —
#       they're rare tokens with no semantic neighbours in the model's
#       vocabulary.  BM25 is a classical TF-IDF-style algorithm that
#       handles exact keyword matching perfectly.
#       Combining BM25 with vector search (hybrid retrieval) gives us
#       the best of both worlds: exact match + semantic understanding.
#
# WHAT: BM25Store wraps the `rank_bm25` library and provides:
#         • build()  — tokenise all docs and build the BM25 index in-RAM
#         • search() — score every doc against a query, return top-k
#         • persist/load — JSON serialisation so the index survives restarts
#
# HOW:  BM25Okapi is the standard BM25 variant used in Elasticsearch.
#       Parameters: k1=1.5 (term frequency saturation), b=0.75 (length norm).
#       We tokenise by splitting on whitespace + stripping non-alphanumeric chars.
#       Code-specific tokenisation also splits on camelCase and snake_case so
#       `parseASTNode` → ["parse", "AST", "Node"] for better recall.

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from loguru import logger
from rank_bm25 import BM25Okapi


def _tokenise(text: str) -> list[str]:
    """
    Code-aware tokeniser.

    Steps:
      1. Split camelCase:  `parseASTNode` → `parse AST Node`
      2. Normalise to lower-case
      3. Split on any non-alphanumeric character (handles snake_case, dots, etc.)
      4. Drop tokens shorter than 2 characters (e.g. single letters, punctuation)
    """
    # Insert space before uppercase runs: parseASTNode → parse AST Node
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    # Lower-case everything and split on non-word chars
    tokens = re.split(r"[^a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= 2]


class BM25Store:
    """
    In-memory BM25 index for lexical (keyword) code search.

    The index is built from a flat list of (doc_id, text) pairs.
    It is complementary to ChromaDB — you query both, then fuse results
    in HybridRetriever using Reciprocal Rank Fusion (RRF).

    Thread safety: build() and search() are read-safe after the initial
    build.  Rebuilding concurrently is not safe — rebuild in a background
    thread before swapping the reference.
    """

    def __init__(self) -> None:
        self._index: Optional[BM25Okapi] = None
        self._doc_ids: list[str] = []       # Parallel list: index i → doc_id
        self._doc_texts: list[str] = []     # Parallel list: index i → raw text
        self._tokenised: list[list[str]] = []

    # ─── Build ────────────────────────────────────────────────────────────────

    def build(self, doc_ids: list[str], texts: list[str]) -> None:
        """
        (Re)build the BM25 index from scratch.

        Args:
            doc_ids: Unique identifiers matching the ChromaDB doc IDs.
            texts:   Raw text content of each document (same order as doc_ids).
        """
        if len(doc_ids) != len(texts):
            raise ValueError(
                f"doc_ids ({len(doc_ids)}) and texts ({len(texts)}) must be the same length"
            )

        logger.info(f"Building BM25 index over {len(texts)} documents …")
        self._doc_ids = list(doc_ids)
        self._doc_texts = list(texts)
        self._tokenised = [_tokenise(t) for t in texts]
        # BM25Okapi(k1=1.5, b=0.75) — standard Elasticsearch defaults
        self._index = BM25Okapi(self._tokenised, k1=1.5, b=0.75)
        logger.info("BM25 index ready.")

    # ─── Search ───────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        k: int = 50,
    ) -> list[tuple[str, float]]:
        """
        Score all documents against *query* and return the top-k.

        Args:
            query: The search query (natural language or code snippet).
            k:     Number of results to return.

        Returns:
            List of (doc_id, bm25_score) sorted by score descending.
            Scores are raw BM25 values (not normalised to [0,1]).
        """
        if self._index is None:
            logger.warning("BM25 index is empty — call build() first.")
            return []

        query_tokens = _tokenise(query)
        if not query_tokens:
            return []

        scores = self._index.get_scores(query_tokens)

        # Pair scores with doc_ids, sort descending, return top-k non-zero
        scored = [
            (self._doc_ids[i], float(scores[i]))
            for i in range(len(scores))
            if scores[i] > 0
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    # ─── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """
        Persist the index to a JSON file.

        We save doc_ids and raw texts; the BM25 index itself is rebuilt
        from texts on load (it's fast enough that serialising the sparse
        matrix is not worth the complexity).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "doc_ids": self._doc_ids,
            "doc_texts": self._doc_texts,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        logger.info(f"BM25 index saved to {path} ({len(self._doc_ids)} docs)")

    def load(self, path: Path) -> None:
        """
        Load a previously saved index and rebuild BM25 from it.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not path.exists():
            raise FileNotFoundError(f"BM25 index not found: {path}")

        payload = json.loads(path.read_text(encoding="utf-8"))
        self.build(payload["doc_ids"], payload["doc_texts"])

    @property
    def size(self) -> int:
        """Number of documents in the index."""
        return len(self._doc_ids)
