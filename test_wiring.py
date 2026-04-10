# tests/test_wiring.py
#
# WHY:  The three features wired in this session — hybrid search, agent
#       fallback, and the GitHub webhook — each span multiple modules.
#       Unit tests for individual modules already exist; this file verifies
#       the *integration* — that the modules are correctly connected through
#       the pipeline, router, and dependency injection layer.
#
# WHAT: Five test classes:
#         TestBM25Rebuild         — rebuild_bm25() populates BM25 from ChromaDB
#         TestHybridSearchWiring  — use_hybrid routes to HybridRetriever, not CodeRetriever
#         TestAgentFallback       — confidence gate fires correctly; high-score bypasses agent
#         TestQueryRouterFlags    — HTTP layer correctly forwards new flags to pipeline
#         TestWebhookEndpoint     — HMAC verification; valid/invalid/unsigned payloads
#
# HOW:  Heavy models (embedding, cross-encoder) are replaced with fakes.
#       Anthropic API calls are mocked at the client level.
#       ChromaDB uses a real PersistentClient against a tmp_path directory.
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── BM25 rebuild ──────────────────────────────────────────────────────────────

class TestBM25Rebuild:
    """Verify that rebuild_bm25() properly populates the BM25Store from ChromaDB."""

    def test_rebuild_from_indexed_corpus(self, settings, vector_store, sample_code_files):
        """
        After indexing, rebuild_bm25() should give BM25 the same documents
        that are in ChromaDB so that keyword queries can find them.
        """
        from src.pipeline.indexer import IndexingPipeline
        from src.pipeline.rag_pipeline import RAGPipeline
        from src.retrieval.bm25_store import BM25Store

        IndexingPipeline(settings, vector_store).index(sample_code_files)

        bm25 = BM25Store()
        pipeline = RAGPipeline(settings, vector_store, bm25_store=bm25)

        assert bm25.size == 0, "BM25 should be empty before rebuild"
        n = pipeline.rebuild_bm25()
        assert n > 0, "rebuild_bm25() should return the number of docs loaded"
        assert bm25.size == n, "BM25 size should match returned count"

    def test_rebuild_populates_content_map(self, settings, vector_store, sample_code_files):
        """
        After rebuild, bm25_store.get_content(doc_id) should return real text
        for any doc_id that is in ChromaDB.
        """
        from src.pipeline.indexer import IndexingPipeline
        from src.pipeline.rag_pipeline import RAGPipeline
        from src.retrieval.bm25_store import BM25Store

        IndexingPipeline(settings, vector_store).index(sample_code_files)
        bm25 = BM25Store()
        pipeline = RAGPipeline(settings, vector_store, bm25_store=bm25)
        pipeline.rebuild_bm25()

        # All (doc_id, content) pairs should be in the content map
        all_entries = bm25.get_all_entries()
        assert len(all_entries) > 0
        doc_id, text = all_entries[0]
        assert bm25.get_content(doc_id) == text

    def test_rebuild_on_empty_chroma_returns_zero(self, settings, vector_store):
        """rebuild_bm25() on an empty ChromaDB should return 0 without crashing."""
        from src.pipeline.rag_pipeline import RAGPipeline
        from src.retrieval.bm25_store import BM25Store

        bm25 = BM25Store()
        pipeline = RAGPipeline(settings, vector_store, bm25_store=bm25)
        n = pipeline.rebuild_bm25()
        assert n == 0

    def test_rebuild_invalidates_hybrid_retriever_cache(
        self, settings, vector_store, sample_code_files
    ):
        """
        After rebuild, pipeline._hybrid should be reset to None so the next
        hybrid call picks up the fresh BM25 state, not the stale empty one.
        """
        from src.pipeline.indexer import IndexingPipeline
        from src.pipeline.rag_pipeline import RAGPipeline
        from src.retrieval.bm25_store import BM25Store

        IndexingPipeline(settings, vector_store).index(sample_code_files)
        bm25 = BM25Store()
        pipeline = RAGPipeline(settings, vector_store, bm25_store=bm25)

        # Force creation of the cached HybridRetriever
        _ = pipeline._get_hybrid()
        assert pipeline._hybrid is not None

        # Rebuild should clear it
        pipeline.rebuild_bm25()
        assert pipeline._hybrid is None, (
            "rebuild_bm25() must reset _hybrid so next call creates a fresh instance "
            "with the updated BM25 index"
        )


# ── Hybrid search wiring ──────────────────────────────────────────────────────

class TestHybridSearchWiring:
    """Verify that use_hybrid=True routes through HybridRetriever and returns results."""

    def test_hybrid_retrieves_results(self, settings, vector_store, sample_code_files):
        """End-to-end: index → rebuild_bm25 → query with use_hybrid → non-empty sources."""
        from src.pipeline.indexer import IndexingPipeline
        from src.pipeline.rag_pipeline import RAGPipeline
        from src.retrieval.bm25_store import BM25Store

        IndexingPipeline(settings, vector_store).index(sample_code_files)
        bm25 = BM25Store()
        pipeline = RAGPipeline(settings, vector_store, bm25_store=bm25)
        pipeline.rebuild_bm25()

        # Mock the generator so we don't need a real API key
        pipeline.generator = MagicMock()
        pipeline.generator.generate.return_value = "Mocked answer"

        response = pipeline.query("authentication password", use_hybrid=True)
        assert len(response.sources) > 0
        assert response.answer == "Mocked answer"

    def test_hybrid_without_bm25_falls_back_to_vector(self, settings, vector_store, sample_code_files):
        """
        When bm25_store is None, use_hybrid=True should log a warning and
        fall back to vector-only rather than crashing.
        """
        from src.pipeline.indexer import IndexingPipeline
        from src.pipeline.rag_pipeline import RAGPipeline

        IndexingPipeline(settings, vector_store).index(sample_code_files)
        # No bm25_store passed — pipeline.bm25_store is None
        pipeline = RAGPipeline(settings, vector_store, bm25_store=None)
        pipeline.generator = MagicMock()
        pipeline.generator.generate.return_value = "Fallback answer"

        # Should not raise — silently falls back to vector
        response = pipeline.query("retry logic", use_hybrid=True)
        assert isinstance(response.sources, list)

    def test_hybrid_uses_shared_id_space(self, settings, vector_store, sample_code_files):
        """
        The BM25Store and ChromaVectorStore must operate on the same doc_id space.
        After rebuild, bm25_store.get_content(id) should return the same content
        as chromadb for any doc_id returned by similarity_search_with_ids().
        """
        from src.pipeline.indexer import IndexingPipeline
        from src.pipeline.rag_pipeline import RAGPipeline
        from src.retrieval.bm25_store import BM25Store

        IndexingPipeline(settings, vector_store).index(sample_code_files)
        bm25 = BM25Store()
        pipeline = RAGPipeline(settings, vector_store, bm25_store=bm25)
        pipeline.rebuild_bm25()

        # Get a real doc_id from ChromaDB
        vector_results = vector_store.similarity_search_with_ids("authentication", k=3)
        assert len(vector_results) > 0, "ChromaDB should have results after indexing"

        doc_id, chroma_content, _, _ = vector_results[0]

        # BM25 should have the same content for that doc_id
        bm25_content = bm25.get_content(doc_id)
        assert bm25_content is not None, (
            f"BM25 did not have content for doc_id {doc_id!r}. "
            "The ID spaces are not aligned — rebuild_bm25() may not be reading "
            "from ChromaDB's get_all_documents() correctly."
        )
        assert bm25_content == chroma_content, (
            "BM25 and ChromaDB content mismatch for the same doc_id — "
            "documents are not stored consistently."
        )

    def test_hybrid_retriever_returns_retrieved_chunks(
        self, settings, vector_store, sample_code_files
    ):
        """HybridRetriever.retrieve() must return list[RetrievedChunk], not FusedResult."""
        from src.pipeline.indexer import IndexingPipeline
        from src.retrieval.bm25_store import BM25Store
        from src.retrieval.hybrid_retriever import HybridRetriever
        from src.retrieval.retriever import RetrievedChunk

        IndexingPipeline(settings, vector_store).index(sample_code_files)
        bm25 = BM25Store()
        # Rebuild BM25 from ChromaDB
        entries = vector_store.get_all_documents()
        ids, texts = zip(*entries)
        bm25.build(list(ids), list(texts))

        retriever = HybridRetriever(vector_store, bm25, top_k=3, candidate_k=10)
        results = retriever.retrieve("password hash")

        assert isinstance(results, list)
        assert all(isinstance(r, RetrievedChunk) for r in results), (
            "HybridRetriever.retrieve() must return RetrievedChunk objects, "
            "not FusedResult or any other type."
        )


# ── Agent fallback confidence gate ───────────────────────────────────────────

class TestAgentFallback:
    """Verify that the confidence gate correctly routes to CodeAgent."""

    def _make_pipeline_with_mock_scores(
        self, settings, vector_store, sample_code_files, top_score: float
    ):
        """
        Helper: build a pipeline where the retriever always returns chunks
        with a fixed relevance_score so we can control the confidence gate.
        """
        from src.pipeline.indexer import IndexingPipeline
        from src.pipeline.rag_pipeline import RAGPipeline
        from src.retrieval.retriever import RetrievedChunk

        IndexingPipeline(settings, vector_store).index(sample_code_files)
        pipeline = RAGPipeline(settings, vector_store)
        pipeline.generator = MagicMock()
        pipeline.generator.generate.return_value = "Standard answer"

        # Force the retriever to return chunks with the desired score
        fake_chunk = RetrievedChunk(
            content="def authenticate(): ...",
            file_path="auth.py", file_name="auth.py",
            language="Python", chunk_index=0, total_chunks=1,
            relevance_score=top_score,
        )
        pipeline.retriever = MagicMock()
        pipeline.retriever.retrieve.return_value = [fake_chunk]
        return pipeline

    def test_low_score_invokes_agent(self, settings, vector_store, sample_code_files):
        """
        When top_chunk_score < threshold and use_agent_fallback=True,
        CodeAgent.run() must be called.
        """
        pipeline = self._make_pipeline_with_mock_scores(
            settings, vector_store, sample_code_files, top_score=0.10
        )

        with patch("src.pipeline.rag_pipeline.CodeAgent") as MockAgent:
            mock_instance = MockAgent.return_value
            mock_instance.run.return_value = MagicMock(
                answer="Agent answer",
                sources=[],
                tool_calls=[],
                iterations=2,
            )
            response = pipeline.query(
                "complex question",
                use_agent_fallback=True,
                agent_confidence_threshold=0.35,
            )

        MockAgent.assert_called_once()
        mock_instance.run.assert_called_once()
        assert response.via_agent is True, (
            "response.via_agent must be True when the agent fallback fires"
        )
        assert response.answer == "Agent answer"

    def test_high_score_does_not_invoke_agent(self, settings, vector_store, sample_code_files):
        """
        When top_chunk_score >= threshold, the standard generator must be used
        and CodeAgent must never be instantiated.
        """
        pipeline = self._make_pipeline_with_mock_scores(
            settings, vector_store, sample_code_files, top_score=0.85
        )

        with patch("src.pipeline.rag_pipeline.CodeAgent") as MockAgent:
            response = pipeline.query(
                "simple question",
                use_agent_fallback=True,
                agent_confidence_threshold=0.35,
            )

        MockAgent.assert_not_called()
        assert response.via_agent is False
        assert response.answer == "Standard answer"

    def test_agent_fallback_disabled_by_default(self, settings, vector_store, sample_code_files):
        """
        use_agent_fallback defaults to False — a low score must NOT route to agent.
        """
        pipeline = self._make_pipeline_with_mock_scores(
            settings, vector_store, sample_code_files, top_score=0.05
        )

        with patch("src.pipeline.rag_pipeline.CodeAgent") as MockAgent:
            response = pipeline.query("any question")  # default: use_agent_fallback=False

        MockAgent.assert_not_called()
        assert response.via_agent is False

    def test_agent_failure_falls_back_to_generation(
        self, settings, vector_store, sample_code_files
    ):
        """
        If CodeAgent.run() raises, the pipeline should catch the exception and
        generate from the weak context rather than propagating the error.
        """
        pipeline = self._make_pipeline_with_mock_scores(
            settings, vector_store, sample_code_files, top_score=0.05
        )

        with patch("src.pipeline.rag_pipeline.CodeAgent") as MockAgent:
            MockAgent.return_value.run.side_effect = RuntimeError("agent exploded")
            response = pipeline.query(
                "question",
                use_agent_fallback=True,
                agent_confidence_threshold=0.35,
            )

        # Should not raise — falls back to standard generation
        assert response.answer == "Standard answer"


# ── HTTP flag forwarding ──────────────────────────────────────────────────────

class TestQueryRouterFlags:
    """
    Verify that the HTTP layer correctly forwards use_hybrid and
    use_agent_fallback to the pipeline, and that via_agent appears in the response.
    """

    @pytest.fixture()
    def mock_pipeline(self):
        """A fully mocked RAGPipeline that records call kwargs."""
        from src.retrieval.retriever import RetrievedChunk
        from src.observability.tracer import QueryTrace

        mock_chunk = RetrievedChunk(
            content="code", file_path="f.py", file_name="f.py",
            language="Python", chunk_index=0, total_chunks=1,
            relevance_score=0.9,
        )
        mock_resp = MagicMock()
        mock_resp.query = "q"
        mock_resp.answer = "a"
        mock_resp.sources = [mock_chunk]
        mock_resp.source_files = ["f.py"]
        mock_resp.via_agent = False
        mock_resp.trace = QueryTrace(query="q", model="m", trace_id="tid123")

        mock = MagicMock()
        mock.query.return_value = mock_resp
        mock.query_stream.return_value = (iter(["a"]), [mock_chunk])
        mock.settings = MagicMock()
        mock.vector_store = MagicMock()
        return mock

    def test_blocking_endpoint_passes_use_hybrid(self, monkeypatch, tmp_path, mock_pipeline):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "c"))

        with patch("src.api.dependencies.get_rag_pipeline", return_value=mock_pipeline), \
             patch("src.vectorstore.chroma_store.HuggingFaceEmbeddings", return_value=MagicMock()):
            from src.api.app import create_app
            from fastapi.testclient import TestClient
            client = TestClient(create_app())

            resp = client.post("/query/", json={
                "question": "test question",
                "use_hybrid": True,
                "use_agent_fallback": True,
                "agent_confidence_threshold": 0.4,
            })
            assert resp.status_code == 200

        call_kwargs = mock_pipeline.query.call_args.kwargs
        assert call_kwargs["use_hybrid"] is True, (
            "use_hybrid must be forwarded from HTTP request to pipeline.query()"
        )
        assert call_kwargs["use_agent_fallback"] is True, (
            "use_agent_fallback must be forwarded from HTTP request to pipeline.query()"
        )
        assert call_kwargs["agent_confidence_threshold"] == pytest.approx(0.4)

    def test_blocking_response_includes_via_agent(self, monkeypatch, tmp_path, mock_pipeline):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "c"))

        mock_pipeline.query.return_value.via_agent = True  # Simulate agent was used

        with patch("src.api.dependencies.get_rag_pipeline", return_value=mock_pipeline), \
             patch("src.vectorstore.chroma_store.HuggingFaceEmbeddings", return_value=MagicMock()):
            from src.api.app import create_app
            from fastapi.testclient import TestClient
            client = TestClient(create_app())
            resp = client.post("/query/", json={"question": "test"})

        body = resp.json()
        assert "via_agent" in body, "QueryResponse must include via_agent field"
        assert body["via_agent"] is True

    def test_stream_endpoint_passes_use_hybrid(self, monkeypatch, tmp_path, mock_pipeline):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "c"))

        with patch("src.api.dependencies.get_rag_pipeline", return_value=mock_pipeline), \
             patch("src.vectorstore.chroma_store.HuggingFaceEmbeddings", return_value=MagicMock()):
            from src.api.app import create_app
            from fastapi.testclient import TestClient
            client = TestClient(create_app())

            with client.stream("POST", "/query/stream", json={
                "question": "streaming test", "use_hybrid": True
            }) as r:
                assert r.status_code == 200

        call_kwargs = mock_pipeline.query_stream.call_args.kwargs
        assert call_kwargs.get("use_hybrid") is True, (
            "use_hybrid must be forwarded from HTTP request to pipeline.query_stream()"
        )


# ── Webhook endpoint ──────────────────────────────────────────────────────────

class TestWebhookEndpoint:
    """
    Verify HMAC verification, payload parsing, and BM25 rebuild
    in the GitHub push webhook handler.
    """

    PUSH_PAYLOAD = {
        "ref": "refs/heads/main",
        "before": "abc1234567890123456789012345678901234567",
        "after":  "def1234567890123456789012345678901234567",
        "repository": {"full_name": "owner/repo"},
    }

    def _sign(self, body: bytes, secret: str) -> str:
        """Reproduce GitHub's HMAC-SHA256 signature."""
        return "sha256=" + hmac.new(
            secret.encode(), body, hashlib.sha256
        ).hexdigest()

    @pytest.fixture()
    def webhook_client(self, monkeypatch, tmp_path):
        """TestClient with all heavy dependencies mocked."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "c"))
        monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "super-secret")

        mock_pipeline = MagicMock()
        mock_rag = MagicMock()
        mock_rag.rebuild_bm25.return_value = 42

        mock_inc = MagicMock()
        mock_inc.index_from_git_diff.return_value = {
            "files_indexed": 3, "chunks_indexed": 12
        }

        with patch("src.api.dependencies.get_indexing_pipeline", return_value=mock_pipeline), \
             patch("src.api.dependencies.get_rag_pipeline", return_value=mock_rag), \
             patch("src.vectorstore.chroma_store.HuggingFaceEmbeddings", return_value=MagicMock()), \
             patch("src.api.routers.index_router.IncrementalIndexer", return_value=mock_inc):
            from src.api.app import create_app
            from fastapi.testclient import TestClient
            yield TestClient(create_app()), mock_rag, mock_inc

    def test_valid_signature_accepted(self, webhook_client):
        client, mock_rag, _ = webhook_client
        body = json.dumps(self.PUSH_PAYLOAD).encode()
        sig = self._sign(body, "super-secret")

        resp = client.post(
            "/index/webhook/github?repo_root=/tmp/repo",
            content=body,
            headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["status"] == "ok"
        assert data["files_indexed"] == 3
        assert data["bm25_docs"] == 42

    def test_invalid_signature_rejected(self, webhook_client):
        client, _, _ = webhook_client
        body = json.dumps(self.PUSH_PAYLOAD).encode()

        resp = client.post(
            "/index/webhook/github?repo_root=/tmp/repo",
            content=body,
            headers={
                "X-Hub-Signature-256": "sha256=badhash000000000000000000000000000000000000000000000000000000000000",
                "Content-Type": "application/json",
            },
        )
        assert resp.status_code == 403, (
            "An invalid HMAC signature must be rejected with 403"
        )

    def test_missing_signature_rejected(self, webhook_client):
        client, _, _ = webhook_client
        body = json.dumps(self.PUSH_PAYLOAD).encode()

        resp = client.post(
            "/index/webhook/github?repo_root=/tmp/repo",
            content=body,
            headers={"Content-Type": "application/json"},
            # No X-Hub-Signature-256 header
        )
        assert resp.status_code == 401, (
            "A missing HMAC signature must be rejected with 401"
        )

    def test_bm25_rebuilt_after_webhook(self, webhook_client):
        """
        After a successful webhook index run, rebuild_bm25() must be called
        so the BM25 store is updated with the newly indexed documents.
        """
        client, mock_rag, _ = webhook_client
        body = json.dumps(self.PUSH_PAYLOAD).encode()
        sig = self._sign(body, "super-secret")

        client.post(
            "/index/webhook/github?repo_root=/tmp/repo",
            content=body,
            headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"},
        )
        mock_rag.rebuild_bm25.assert_called_once(), (
            "rebuild_bm25() must be called after every webhook-triggered index run "
            "so the BM25 singleton stays in sync with ChromaDB"
        )

    def test_unsigned_webhook_allowed_without_secret(self, monkeypatch, tmp_path):
        """
        When GITHUB_WEBHOOK_SECRET is not set, unsigned webhooks are accepted
        with a warning (useful for local development / testing).
        """
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "c"))
        monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)

        mock_rag = MagicMock()
        mock_rag.rebuild_bm25.return_value = 0
        mock_inc = MagicMock()
        mock_inc.index_from_git_diff.return_value = {"files_indexed": 0, "chunks_indexed": 0}

        with patch("src.api.dependencies.get_indexing_pipeline", return_value=MagicMock()), \
             patch("src.api.dependencies.get_rag_pipeline", return_value=mock_rag), \
             patch("src.vectorstore.chroma_store.HuggingFaceEmbeddings", return_value=MagicMock()), \
             patch("src.api.routers.index_router.IncrementalIndexer", return_value=mock_inc):
            from src.api.app import create_app
            from fastapi.testclient import TestClient
            client = TestClient(create_app())

            body = json.dumps(self.PUSH_PAYLOAD).encode()
            resp = client.post(
                "/index/webhook/github?repo_root=/tmp/repo",
                content=body,
                headers={"Content-Type": "application/json"},
                # No signature — should be allowed without secret configured
            )
        assert resp.status_code == 200
