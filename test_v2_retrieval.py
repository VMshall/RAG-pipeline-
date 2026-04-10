# tests/test_v2_retrieval.py
#
# WHY:  Each new retrieval component (BM25, hybrid, reranker, HyDE) needs
#       unit tests that validate its core contract without requiring real
#       API calls or downloading large models.
#
# HOW:  BM25 and hybrid tests use real BM25 math (no mocks needed — it's
#       pure Python).  Reranker and HyDE tests use lightweight mocks
#       so tests run fast without GPU or internet access.

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.bm25_store import BM25Store, _tokenise
from src.retrieval.retriever import RetrievedChunk


# ── BM25Store ─────────────────────────────────────────────────────────────────

class TestBM25Tokeniser:

    def test_splits_camel_case(self):
        tokens = _tokenise("parseASTNode")
        assert "parse" in tokens
        assert "ast" in tokens or "AST".lower() in tokens

    def test_splits_on_underscore(self):
        tokens = _tokenise("retry_with_backoff")
        assert "retry" in tokens
        assert "with" in tokens
        assert "backoff" in tokens

    def test_drops_short_tokens(self):
        tokens = _tokenise("a b c def")
        assert "a" not in tokens
        assert "b" not in tokens
        assert "def" in tokens

    def test_lower_cases_everything(self):
        tokens = _tokenise("ERR_INSUFFICIENT_FUNDS")
        assert all(t == t.lower() for t in tokens)

    def test_strips_punctuation(self):
        tokens = _tokenise("func(x int) error {")
        assert "{" not in tokens
        assert "(" not in tokens
        assert "func" in tokens


class TestBM25Store:

    DOCS = [
        ("doc_auth", "def authenticate(password: str) -> bool: return check_hash(password)"),
        ("doc_retry", "def retry(max_attempts=3): for i in range(max_attempts): try: return fn()"),
        ("doc_parse", "class Parser: def parse_ast(source): return ast.parse(source)"),
        ("doc_db",    "def connect_database(url: str): return psycopg2.connect(url)"),
    ]

    def test_build_and_search_returns_results(self):
        store = BM25Store()
        ids, texts = zip(*self.DOCS)
        store.build(list(ids), list(texts))

        results = store.search("authentication password", k=3)
        assert len(results) > 0
        assert results[0][0] == "doc_auth"  # auth doc should rank highest

    def test_exact_identifier_found(self):
        store = BM25Store()
        ids, texts = zip(*self.DOCS)
        store.build(list(ids), list(texts))

        results = store.search("parse_ast", k=5)
        result_ids = [r[0] for r in results]
        assert "doc_parse" in result_ids

    def test_empty_query_returns_empty(self):
        store = BM25Store()
        store.build(["a"], ["some content here"])
        assert store.search("") == []

    def test_search_before_build_returns_empty(self):
        store = BM25Store()
        assert store.search("anything") == []

    def test_mismatched_lengths_raise(self):
        store = BM25Store()
        with pytest.raises(ValueError, match="same length"):
            store.build(["id1", "id2"], ["text1"])

    def test_persist_and_reload(self, tmp_path: Path):
        store = BM25Store()
        ids, texts = zip(*self.DOCS)
        store.build(list(ids), list(texts))

        save_path = tmp_path / "bm25.json"
        store.save(save_path)

        store2 = BM25Store()
        store2.load(save_path)

        results = store2.search("retry attempts", k=3)
        assert results[0][0] == "doc_retry"

    def test_load_missing_file_raises(self, tmp_path: Path):
        store = BM25Store()
        with pytest.raises(FileNotFoundError):
            store.load(tmp_path / "nonexistent.json")

    def test_scores_sorted_descending(self):
        store = BM25Store()
        ids, texts = zip(*self.DOCS)
        store.build(list(ids), list(texts))

        results = store.search("database connect", k=4)
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_size_property(self):
        store = BM25Store()
        store.build(["a", "b", "c"], ["x", "y", "z"])
        assert store.size == 3


# ── CrossEncoderReranker ──────────────────────────────────────────────────────

class TestCrossEncoderReranker:
    """Tests the reranker interface without loading the actual CrossEncoder model."""

    def _make_chunks(self, n: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                content=f"def function_{i}(): pass",
                file_path=f"file_{i}.py",
                file_name=f"file_{i}.py",
                language="Python",
                chunk_index=0,
                total_chunks=1,
                relevance_score=1.0 - i * 0.1,
            )
            for i in range(n)
        ]

    def test_rerank_returns_correct_count(self):
        import numpy as np
        with patch("src.retrieval.reranker.CrossEncoder") as MockCE:
            mock_instance = MagicMock()
            # Return scores where the last chunk scores highest (reversal test)
            mock_instance.predict.return_value = np.array([0.1, 0.3, 0.9, 0.5, 0.2])
            MockCE.return_value = mock_instance

            from src.retrieval.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker()
            chunks = self._make_chunks(5)
            ranked = reranker.rerank("test query", chunks, top_k=3)

            assert len(ranked) == 3

    def test_rerank_sorts_by_score_desc(self):
        import numpy as np
        with patch("src.retrieval.reranker.CrossEncoder") as MockCE:
            mock_instance = MagicMock()
            mock_instance.predict.return_value = np.array([0.1, 0.9, 0.5])
            MockCE.return_value = mock_instance

            from src.retrieval.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker()
            chunks = self._make_chunks(3)
            ranked = reranker.rerank("query", chunks)

            scores = [r.rerank_score for r in ranked]
            assert scores == sorted(scores, reverse=True)

    def test_rerank_empty_returns_empty(self):
        with patch("src.retrieval.reranker.CrossEncoder") as MockCE:
            MockCE.return_value = MagicMock()
            from src.retrieval.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker()
            assert reranker.rerank("query", []) == []

    def test_rerank_and_unwrap_updates_scores(self):
        import numpy as np
        with patch("src.retrieval.reranker.CrossEncoder") as MockCE:
            mock_instance = MagicMock()
            mock_instance.predict.return_value = np.array([0.8, 0.3])
            MockCE.return_value = mock_instance

            from src.retrieval.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker()
            chunks = self._make_chunks(2)
            result = reranker.rerank_and_unwrap("query", chunks, top_k=2)

            # All results should be RetrievedChunk with updated scores
            assert all(isinstance(c, RetrievedChunk) for c in result)
            assert result[0].relevance_score > result[1].relevance_score


# ── HyDE ─────────────────────────────────────────────────────────────────────

class TestHyDERetriever:

    def test_uses_hypothesis_for_search(self, settings, vector_store, sample_code_files):
        """HyDE should call the LLM to generate a hypothesis and search with it."""
        from src.pipeline.indexer import IndexingPipeline
        IndexingPipeline(settings, vector_store).index(sample_code_files)

        with patch("src.retrieval.hyde.anthropic.Anthropic") as MockClient:
            mock_msg = MagicMock()
            mock_msg.content = [MagicMock(text="def hash_password(password: str) -> str:\n    return hashlib.sha256(password.encode()).hexdigest()")]
            MockClient.return_value.messages.create.return_value = mock_msg

            from src.retrieval.hyde import HyDERetriever
            hyde = HyDERetriever(settings, vector_store, top_k=3)
            chunks = hyde.retrieve("password hashing")

            # Should have searched with the hypothesis
            assert MockClient.return_value.messages.create.called
            assert len(chunks) > 0

    def test_falls_back_on_llm_failure(self, settings, vector_store, sample_code_files):
        """On LLM failure, HyDE should fall back to using the raw query."""
        from src.pipeline.indexer import IndexingPipeline
        IndexingPipeline(settings, vector_store).index(sample_code_files)

        with patch("src.retrieval.hyde.anthropic.Anthropic") as MockClient:
            MockClient.return_value.messages.create.side_effect = Exception("API error")

            from src.retrieval.hyde import HyDERetriever
            hyde = HyDERetriever(settings, vector_store, top_k=3)
            # Should not raise — falls back gracefully
            chunks = hyde.retrieve("authentication")
            assert isinstance(chunks, list)


# ── Query rewriter ────────────────────────────────────────────────────────────

class TestQueryRewriter:

    def test_returns_multiple_queries(self, settings):
        with patch("src.query.rewriter.anthropic.Anthropic") as MockClient:
            mock_msg = MagicMock()
            mock_msg.content = [MagicMock(text="authentication middleware check\nverify JWT token\nlogin session validation")]
            MockClient.return_value.messages.create.return_value = mock_msg

            from src.query.rewriter import QueryRewriter
            rewriter = QueryRewriter(settings)
            queries = rewriter.rewrite("how does login work?")

            assert len(queries) >= 2
            assert "how does login work?" in queries  # Original always included

    def test_falls_back_on_llm_failure(self, settings):
        with patch("src.query.rewriter.anthropic.Anthropic") as MockClient:
            MockClient.return_value.messages.create.side_effect = Exception("timeout")

            from src.query.rewriter import QueryRewriter
            rewriter = QueryRewriter(settings)
            queries = rewriter.rewrite("my query")

            assert queries == ["my query"]  # Falls back to original only

    def test_deduplicates_queries(self, settings):
        with patch("src.query.rewriter.anthropic.Anthropic") as MockClient:
            mock_msg = MagicMock()
            # LLM returns the original query as one of its suggestions
            mock_msg.content = [MagicMock(text="how does login work?\nlogin authentication flow\nuser session creation")]
            MockClient.return_value.messages.create.return_value = mock_msg

            from src.query.rewriter import QueryRewriter
            rewriter = QueryRewriter(settings)
            queries = rewriter.rewrite("how does login work?")

            # Original should not appear twice
            assert queries.count("how does login work?") == 1


# ── Self-query extractor ──────────────────────────────────────────────────────

class TestSelfQueryExtractor:

    def test_extracts_language_filter(self, settings):
        with patch("src.query.self_query.anthropic.Anthropic") as MockClient:
            mock_msg = MagicMock()
            mock_msg.content = [MagicMock(text='{"language": "Go"}')]
            MockClient.return_value.messages.create.return_value = mock_msg

            from src.query.self_query import SelfQueryExtractor
            extractor = SelfQueryExtractor(settings)
            filters = extractor.extract("How does the Go scraper work?")

            assert filters.language == "Go"
            assert filters.has_filters is True

    def test_extracts_directory_filter(self, settings):
        with patch("src.query.self_query.anthropic.Anthropic") as MockClient:
            mock_msg = MagicMock()
            mock_msg.content = [MagicMock(text='{"directory": "auth"}')]
            MockClient.return_value.messages.create.return_value = mock_msg

            from src.query.self_query import SelfQueryExtractor
            extractor = SelfQueryExtractor(settings)
            filters = extractor.extract("What does the auth module do?")

            assert filters.directory == "auth"

    def test_no_filters_for_general_query(self, settings):
        with patch("src.query.self_query.anthropic.Anthropic") as MockClient:
            mock_msg = MagicMock()
            mock_msg.content = [MagicMock(text="{}")]
            MockClient.return_value.messages.create.return_value = mock_msg

            from src.query.self_query import SelfQueryExtractor
            extractor = SelfQueryExtractor(settings)
            filters = extractor.extract("What does this codebase do?")

            assert filters.has_filters is False
            assert filters.to_chroma_where() is None

    def test_returns_empty_on_json_parse_error(self, settings):
        with patch("src.query.self_query.anthropic.Anthropic") as MockClient:
            mock_msg = MagicMock()
            mock_msg.content = [MagicMock(text="not valid json {{{")]
            MockClient.return_value.messages.create.return_value = mock_msg

            from src.query.self_query import SelfQueryExtractor
            extractor = SelfQueryExtractor(settings)
            filters = extractor.extract("anything")

            # Should not raise — returns empty filters
            assert filters.has_filters is False
