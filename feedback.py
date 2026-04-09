# src/observability/feedback.py
#
# WHY:  User feedback (thumbs up/down, free-text comments) is the highest-
#       signal data source for improving a RAG system. It tells you exactly
#       which queries fail and which succeed, enabling:
#         • Identifying retrieval failures (right files not found)
#         • Detecting generation failures (correct chunks but bad answer)
#         • Building a golden test set from successful queries
#         • Fine-tuning the embedding model on hard negatives
#
# WHAT: FeedbackStore:
#         • submit(trace_id, rating, comment) → stores to JSONL
#         • get_recent(n) → last N feedback records
#         • get_stats() → rating distribution, common failure patterns
#
# HOW:  JSONL storage (one JSON object per line) keeps the implementation
#       simple and the data portable. In production you'd swap this for
#       a real DB (Postgres, Supabase) but the interface stays the same.

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger


@dataclass
class FeedbackRecord:
    """One user feedback entry linked to a specific query trace."""

    feedback_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    trace_id: str = ""                   # Links to QueryTrace.trace_id
    rating: int = 0                      # 1 = thumbs up, -1 = thumbs down, 0 = neutral
    comment: Optional[str] = None        # Optional free-text from the user
    failure_type: Optional[str] = None   # "wrong_file" | "wrong_answer" | "incomplete"
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    user_id: Optional[str] = None


class FeedbackStore:
    """
    Persists and retrieves user feedback in a JSONL file.

    Thread safety: append operations on most OS/filesystems are atomic
    for writes < 4096 bytes (one JSON line).  For concurrent high-throughput
    writes, replace with a DB-backed store.
    """

    def __init__(self, log_path: Path = Path("logs/feedback.jsonl")) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def submit(
        self,
        trace_id: str,
        rating: int,
        comment: Optional[str] = None,
        failure_type: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> FeedbackRecord:
        """
        Record a piece of user feedback.

        Args:
            trace_id:     The trace_id from the QueryTrace this feedback refers to.
            rating:       1 (positive), -1 (negative), 0 (neutral).
            comment:      Optional free-text comment.
            failure_type: Structured failure category for automated analysis.
            user_id:      Optional user identifier for RBAC-aware analysis.

        Returns:
            The persisted FeedbackRecord.
        """
        record = FeedbackRecord(
            trace_id=trace_id,
            rating=rating,
            comment=comment,
            failure_type=failure_type,
            user_id=user_id,
        )

        try:
            line = json.dumps(asdict(record), ensure_ascii=False, default=str)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            logger.info(
                f"Feedback recorded: trace={trace_id} rating={rating} "
                f"failure_type={failure_type}"
            )
        except Exception as exc:
            logger.warning(f"Feedback write failed: {exc}")

        return record

    def get_recent(self, n: int = 50) -> list[dict]:
        """Return the N most recent feedback entries."""
        if not self.log_path.exists():
            return []
        try:
            lines = self.log_path.read_text(encoding="utf-8").strip().split("\n")
            return [json.loads(line) for line in lines[-n:] if line.strip()]
        except Exception as exc:
            logger.warning(f"Failed to read feedback: {exc}")
            return []

    def get_stats(self) -> dict:
        """
        Aggregate feedback statistics.

        Returns counts, ratios, and most common failure types to help
        prioritise improvements.
        """
        records = self.get_recent(n=1000)
        if not records:
            return {"total": 0}

        total = len(records)
        positive = sum(1 for r in records if r.get("rating", 0) > 0)
        negative = sum(1 for r in records if r.get("rating", 0) < 0)

        # Count failure types
        failure_counts: dict[str, int] = {}
        for r in records:
            ft = r.get("failure_type")
            if ft:
                failure_counts[ft] = failure_counts.get(ft, 0) + 1

        top_failures = sorted(failure_counts.items(), key=lambda x: x[1], reverse=True)

        return {
            "total": total,
            "positive": positive,
            "negative": negative,
            "neutral": total - positive - negative,
            "positive_rate_pct": round(positive / total * 100, 1),
            "negative_rate_pct": round(negative / total * 100, 1),
            "top_failure_types": dict(top_failures[:5]),
        }
