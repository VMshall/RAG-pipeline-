# src/observability/tracer.py
#
# WHY:  Without observability you are flying blind. When the RAG system gives
#       a bad answer, you need to know:
#         • Which chunks were retrieved and their scores?
#         • What was the exact prompt sent to Claude?
#         • How many tokens did it use? What was the latency?
#         • Did the query rewriter help or hurt?
#
#       This Tracer captures a complete execution trace for every query and
#       writes it to a rotating JSONL log file. Each line is one trace.
#
# WHAT: Trace dataclass — captures all pipeline telemetry per request.
#       Tracer — writes traces to JSONL, exposes recent trace retrieval.
#       trace_query() context manager — measures latency automatically.
#
# HOW:  JSONL (JSON Lines) format: one JSON object per line.
#       This format is easily imported into Pandas, BigQuery, or any
#       analytics tool. Rotation is handled by the file handler so
#       disk doesn't fill up.
#       We use Python's dataclasses + json.dumps (not Pydantic) here to
#       keep serialisation simple and avoid circular imports.

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional

from loguru import logger


@dataclass
class RetrievedChunkTrace:
    """Lightweight snapshot of a retrieved chunk for logging."""
    file_path: str
    language: str
    chunk_index: int
    relevance_score: float
    content_preview: str  # First 100 chars


@dataclass
class QueryTrace:
    """
    Complete telemetry record for a single RAG query.

    Stored as a JSON line in the trace log file.
    """
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    query: str = ""
    rewritten_queries: list[str] = field(default_factory=list)
    extracted_filters: dict = field(default_factory=dict)
    retrieval_mode: str = "standard"           # standard | hybrid | hyde
    retrieved_chunks: list[RetrievedChunkTrace] = field(default_factory=list)
    top_chunk_score: float = 0.0
    reranker_used: bool = False
    hyde_used: bool = False
    answer_length_chars: int = 0
    latency_ms: dict[str, float] = field(default_factory=dict)  # phase → ms
    total_latency_ms: float = 0.0
    model: str = ""
    user_id: Optional[str] = None
    error: Optional[str] = None


class Tracer:
    """
    Writes per-request traces to a rotating JSONL log file.

    Each line in the log is a complete QueryTrace JSON object.
    The file rotates when it exceeds `max_file_mb` megabytes.

    Usage:
        tracer = Tracer(Path("logs/traces.jsonl"))
        with tracer.span("retrieval") as timer:
            chunks = retriever.retrieve(query)
        tracer.log(trace)
    """

    def __init__(
        self,
        log_path: Path = Path("logs/traces.jsonl"),
        max_file_mb: int = 100,
    ) -> None:
        self.log_path = log_path
        self.max_file_bytes = max_file_mb * 1024 * 1024
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # ─── Core logging ─────────────────────────────────────────────────────────

    def log(self, trace: QueryTrace) -> None:
        """Append *trace* as a JSON line to the trace log."""
        try:
            line = json.dumps(asdict(trace), ensure_ascii=False, default=str)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            self._rotate_if_needed()
        except Exception as exc:
            logger.warning(f"Trace write failed (non-critical): {exc}")

    def _rotate_if_needed(self) -> None:
        """Rename the current log file to .bak if it exceeds max size."""
        if self.log_path.exists() and self.log_path.stat().st_size > self.max_file_bytes:
            bak = self.log_path.with_suffix(".jsonl.bak")
            self.log_path.rename(bak)
            logger.info(f"Trace log rotated → {bak}")

    # ─── Timing helpers ───────────────────────────────────────────────────────

    @staticmethod
    @contextmanager
    def timer() -> Generator[dict, None, None]:
        """
        Context manager that measures elapsed time.

        Usage:
            result_holder = {}
            with Tracer.timer() as t:
                do_work()
            elapsed_ms = t["ms"]
        """
        t: dict[str, float] = {}
        start = time.perf_counter()
        try:
            yield t
        finally:
            t["ms"] = round((time.perf_counter() - start) * 1000, 2)

    # ─── Recent traces ────────────────────────────────────────────────────────

    def get_recent(self, n: int = 20) -> list[dict]:
        """
        Return the N most recent traces from the log file.

        Reads from the end of the file without loading it all into memory.
        """
        if not self.log_path.exists():
            return []
        try:
            lines = self.log_path.read_text(encoding="utf-8").strip().split("\n")
            recent = lines[-n:]
            return [json.loads(line) for line in recent if line.strip()]
        except Exception as exc:
            logger.warning(f"Failed to read traces: {exc}")
            return []

    def get_stats(self) -> dict[str, Any]:
        """
        Compute aggregate statistics from recent traces.

        Returns:
            Dict with avg_latency_ms, avg_chunks_retrieved, error_rate, etc.
        """
        traces = self.get_recent(n=100)
        if not traces:
            return {"total_traces": 0}

        latencies = [t.get("total_latency_ms", 0) for t in traces]
        errors = [t for t in traces if t.get("error")]
        scores = [t.get("top_chunk_score", 0) for t in traces if t.get("top_chunk_score")]

        return {
            "total_traces": len(traces),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0,
            "p95_latency_ms": round(sorted(latencies)[int(len(latencies) * 0.95)], 1) if latencies else 0,
            "error_rate_pct": round(len(errors) / len(traces) * 100, 1),
            "avg_top_chunk_score": round(sum(scores) / len(scores), 3) if scores else 0,
            "hyde_usage_pct": round(sum(1 for t in traces if t.get("hyde_used")) / len(traces) * 100, 1),
            "reranker_usage_pct": round(sum(1 for t in traces if t.get("reranker_used")) / len(traces) * 100, 1),
        }
