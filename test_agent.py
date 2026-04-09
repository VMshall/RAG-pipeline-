# tests/test_agent.py
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.auth.rbac import PathPermission, RBACConfig, RBACFilter, UserContext
from src.retrieval.retriever import RetrievedChunk


# ── RBAC ─────────────────────────────────────────────────────────────────────

class TestRBACConfig:

    def test_permissive_config_allows_all(self):
        config = RBACConfig.permissive()
        roles = config.get_allowed_roles("payments/processor.py")
        assert "viewer" in roles

    def test_restricted_path_blocks_viewer(self):
        config = RBACConfig([
            PathPermission("payments/**", ["developer", "admin"]),
            PathPermission("**", ["viewer", "developer", "admin"]),
        ])
        allowed = config.get_allowed_roles("payments/charge.py")
        assert "viewer" not in allowed
        assert "developer" in allowed

    def test_catch_all_allows_normal_files(self):
        config = RBACConfig([
            PathPermission("internal/**", ["admin"]),
            PathPermission("**", ["viewer", "developer", "admin"]),
        ])
        allowed = config.get_allowed_roles("src/utils.py")
        assert "viewer" in allowed

    def test_metadata_tags_produces_comma_string(self):
        config = RBACConfig([PathPermission("**", ["a", "b", "c"])])
        tags = config.get_metadata_tags("any/file.py")
        assert tags["permitted_roles"] == "a,b,c"


class TestRBACFilter:

    def _make_chunk(self, file_path: str, permitted_roles: str = "") -> RetrievedChunk:
        chunk = RetrievedChunk(
            content="x = 1",
            file_path=file_path,
            file_name=file_path.split("/")[-1],
            language="Python",
            chunk_index=0,
            total_chunks=1,
            relevance_score=0.9,
        )
        # Simulate metadata stored in the chunk (normally from ChromaDB)
        chunk.metadata = {"permitted_roles": permitted_roles}  # type: ignore[attr-defined]
        return chunk

    def test_admin_sees_all_chunks(self):
        chunks = [
            self._make_chunk("payments/charge.py", "developer,admin"),
            self._make_chunk("internal/secrets.py", "admin"),
            self._make_chunk("src/utils.py", "viewer,developer,admin"),
        ]
        admin = UserContext.admin()
        result = RBACFilter.filter(chunks, admin)
        assert len(result) == 3

    def test_viewer_blocked_from_restricted_chunks(self):
        chunks = [
            self._make_chunk("payments/charge.py", "developer,admin"),
            self._make_chunk("src/utils.py", "viewer,developer,admin"),
        ]
        viewer = UserContext(user_id="alice", roles=["viewer"])
        result = RBACFilter.filter(chunks, viewer)
        assert len(result) == 1
        assert result[0].file_path == "src/utils.py"

    def test_chunk_without_tag_passes_through(self):
        """Backward compatibility: untagged chunks should not be blocked."""
        chunks = [self._make_chunk("old_file.py", "")]  # No tag
        viewer = UserContext(user_id="bob", roles=["viewer"])
        result = RBACFilter.filter(chunks, viewer)
        assert len(result) == 1

    def test_developer_sees_dev_and_public_chunks(self):
        chunks = [
            self._make_chunk("payments/charge.py", "developer,admin"),
            self._make_chunk("internal/secrets.py", "admin"),
            self._make_chunk("src/utils.py", "viewer,developer,admin"),
        ]
        dev = UserContext(user_id="charlie", roles=["developer"])
        result = RBACFilter.filter(chunks, dev)
        assert len(result) == 2
        file_paths = {c.file_path for c in result}
        assert "internal/secrets.py" not in file_paths

    def test_user_context_from_jwt(self):
        """JWT decoding should populate user_id and roles."""
        from jose import jwt as _jwt
        secret = "test_secret"
        payload = {"sub": "user123", "roles": ["developer"], "email": "dev@example.com"}
        token = _jwt.encode(payload, secret, algorithm="HS256")

        user = UserContext.from_jwt(token, secret)
        assert user.user_id == "user123"
        assert "developer" in user.roles
        assert user.email == "dev@example.com"


# ── CodeAgent ─────────────────────────────────────────────────────────────────

class TestCodeAgent:
    """Tests the agent loop with mocked Anthropic client."""

    def _make_text_response(self, text: str):
        """Create a mock Anthropic response that returns text (end_turn)."""
        mock_block = MagicMock()
        mock_block.type = "text"
        mock_block.text = text

        mock_resp = MagicMock()
        mock_resp.stop_reason = "end_turn"
        mock_resp.content = [mock_block]
        return mock_resp

    def _make_tool_response(self, tool_name: str, tool_input: dict):
        """Create a mock response that triggers a tool call."""
        tool_block = MagicMock()
        tool_block.type = "tool_use"
        tool_block.name = tool_name
        tool_block.input = tool_input
        tool_block.id = f"call_{tool_name}"

        mock_resp = MagicMock()
        mock_resp.stop_reason = "tool_use"
        mock_resp.content = [tool_block]
        return mock_resp

    def test_single_shot_answer(self, settings, vector_store, sample_code_files):
        """Agent that immediately answers without tool calls."""
        from src.pipeline.indexer import IndexingPipeline
        IndexingPipeline(settings, vector_store).index(sample_code_files)

        with patch("src.pipeline.agent.anthropic.Anthropic") as MockClient:
            final = self._make_text_response("The answer is in auth.py.")
            MockClient.return_value.messages.create.return_value = final

            from src.pipeline.agent import CodeAgent
            agent = CodeAgent(settings, vector_store)
            result = agent.run("What does auth.py do?")

            assert result.answer == "The answer is in auth.py."
            assert result.iterations == 1
            assert result.tool_calls == []

    def test_one_tool_call_then_answer(self, settings, vector_store, sample_code_files):
        """Agent that makes one tool call, gets results, then answers."""
        from src.pipeline.indexer import IndexingPipeline
        IndexingPipeline(settings, vector_store).index(sample_code_files)

        with patch("src.pipeline.agent.anthropic.Anthropic") as MockClient:
            tool_resp = self._make_tool_response("search_code", {"query": "hash password"})
            final_resp = self._make_text_response("Password is hashed in auth.py.")
            MockClient.return_value.messages.create.side_effect = [tool_resp, final_resp]

            from src.pipeline.agent import CodeAgent
            agent = CodeAgent(settings, vector_store)
            result = agent.run("How is the password hashed?")

            assert result.iterations == 2
            assert len(result.tool_calls) == 1
            assert result.tool_calls[0]["tool"] == "search_code"
            assert "auth" in result.answer.lower()

    def test_max_iterations_stops_loop(self, settings, vector_store, sample_code_files):
        """Agent should stop at max_iterations even if LLM keeps calling tools."""
        from src.pipeline.indexer import IndexingPipeline
        IndexingPipeline(settings, vector_store).index(sample_code_files)

        with patch("src.pipeline.agent.anthropic.Anthropic") as MockClient:
            # Always return a tool call — never ends
            forever_tool = self._make_tool_response("grep_exact", {"pattern": "foo"})
            MockClient.return_value.messages.create.return_value = forever_tool

            from src.pipeline.agent import CodeAgent
            agent = CodeAgent(settings, vector_store)
            result = agent.run("infinite question", max_iterations=3)

            assert result.iterations == 3  # Capped at max_iterations

    def test_read_file_tool_with_repo_root(self, settings, vector_store, sample_code_files):
        """read_file tool should return file content when repo_root is set."""
        with patch("src.pipeline.agent.anthropic.Anthropic") as MockClient:
            MockClient.return_value.messages.create.return_value = MagicMock()

            from src.pipeline.agent import CodeAgent
            agent = CodeAgent(settings, vector_store, repo_root=sample_code_files)

            result = agent._tool_read_file("utils.py")
            assert "def add" in result or "utils.py" in result

    def test_read_file_without_repo_root_returns_error(self, settings, vector_store):
        with patch("src.pipeline.agent.anthropic.Anthropic"):
            from src.pipeline.agent import CodeAgent
            agent = CodeAgent(settings, vector_store, repo_root=None)

            result = agent._tool_read_file("any/file.py")
            assert "Error" in result


# ── Observability ─────────────────────────────────────────────────────────────

class TestTracer:

    def test_log_and_retrieve(self, tmp_path: Path):
        from src.observability.tracer import QueryTrace, Tracer
        tracer = Tracer(log_path=tmp_path / "traces.jsonl")

        trace = QueryTrace(query="test query", model="claude-opus-4-5", total_latency_ms=250.0)
        tracer.log(trace)

        recent = tracer.get_recent(n=5)
        assert len(recent) == 1
        assert recent[0]["query"] == "test query"

    def test_stats_on_multiple_traces(self, tmp_path: Path):
        from src.observability.tracer import QueryTrace, Tracer
        tracer = Tracer(log_path=tmp_path / "traces.jsonl")

        for i in range(5):
            trace = QueryTrace(
                query=f"query {i}",
                model="claude-opus-4-5",
                total_latency_ms=float(100 + i * 50),
                top_chunk_score=0.8,
            )
            tracer.log(trace)

        stats = tracer.get_stats()
        assert stats["total_traces"] == 5
        assert stats["avg_latency_ms"] > 0
        assert stats["error_rate_pct"] == 0.0


class TestFeedbackStore:

    def test_submit_and_retrieve(self, tmp_path: Path):
        from src.observability.feedback import FeedbackStore
        store = FeedbackStore(log_path=tmp_path / "feedback.jsonl")

        record = store.submit(trace_id="abc123", rating=-1, failure_type="wrong_file")
        assert record.feedback_id

        recent = store.get_recent(n=5)
        assert len(recent) == 1
        assert recent[0]["rating"] == -1

    def test_stats_positive_rate(self, tmp_path: Path):
        from src.observability.feedback import FeedbackStore
        store = FeedbackStore(log_path=tmp_path / "feedback.jsonl")

        store.submit("t1", rating=1)
        store.submit("t2", rating=1)
        store.submit("t3", rating=-1)

        stats = store.get_stats()
        assert stats["positive"] == 2
        assert stats["negative"] == 1
        assert abs(stats["positive_rate_pct"] - 66.7) < 1
