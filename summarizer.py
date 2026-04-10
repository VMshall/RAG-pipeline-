# src/ingestion/summarizer.py
#
# WHY:  A RAG system that only retrieves function-level chunks struggles with
#       high-level architectural questions: "What does this repo do?",
#       "How is the authentication system structured?", "Which module handles
#       payment processing?"
#
#       Hierarchical summarization solves this by generating:
#         • File summaries:   2-3 sentences about what each file does
#         • Module summaries: summaries of directories (logical modules)
#         • Repo summary:     one paragraph about the whole codebase
#
#       These summaries are injected as special chunks in ChromaDB so a query
#       like "payment architecture" can retrieve the module summary that points
#       to the right files, and then the specific chunks are fetched in a
#       second hop.
#
#       Additionally, each chunk's metadata stores its file's summary so the
#       LLM always has context about WHERE the chunk lives — even if the chunk
#       itself is a 10-line function with no module-level docstring.
#
# WHAT: HierarchicalSummarizer:
#         • generate_file_summary(content, file_path) → str
#         • generate_repo_summary(file_summaries) → str
#         • summaries are stored as special "summary" doc type in ChromaDB
#
# HOW:  We use Claude with a very constrained prompt (max_tokens=200)
#       to keep costs and latency low.  File summaries are cached to disk
#       so re-indexing is cheap — only changed files get re-summarised.

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import anthropic
from loguru import logger

from src.config.settings import Settings

_FILE_SUMMARY_PROMPT = """\
Summarize what the following source code file does in 2-3 sentences.
Be specific: mention key functions, classes, patterns, and dependencies.
Output ONLY the summary — no preamble, no filename, no markdown.

File: {file_path}
```
{content_preview}
```"""

_REPO_SUMMARY_PROMPT = """\
You are given summaries of every file in a codebase.
Write a 3-5 sentence overview of what this codebase does:
its purpose, main components, and architecture.
Output ONLY the overview — no preamble, no bullet points.

File summaries:
{file_summaries}"""


class HierarchicalSummarizer:
    """
    Generates and caches file-level and repo-level summaries using Claude.

    Summaries are written to ChromaDB as special chunks (doc_type="summary")
    so they participate in retrieval alongside regular code chunks.
    They also get stored in chunk metadata so the LLM always knows the
    context of every retrieved function.
    """

    def __init__(
        self,
        settings: Settings,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.settings = settings
        # Use a fast/cheap model for summaries
        self._model = "claude-haiku-4-5-20251001"
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        # Cache: content_hash → summary string (JSON file)
        self._cache_dir = cache_dir or (settings.chroma_persist_dir / "summary_cache")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, str] = self._load_cache()

    # ─── Cache management ─────────────────────────────────────────────────────

    def _cache_path(self) -> Path:
        return self._cache_dir / "summaries.json"

    def _load_cache(self) -> dict[str, str]:
        p = self._cache_path()
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        self._cache_path().write_text(json.dumps(self._cache, indent=2))

    def _content_key(self, content: str) -> str:
        """SHA-256 hash of content — used as cache key."""
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    # ─── LLM calls ────────────────────────────────────────────────────────────

    def _call_llm(self, prompt: str, max_tokens: int = 200) -> str:
        """Thin wrapper around Anthropic messages.create."""
        response = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    # ─── Public API ───────────────────────────────────────────────────────────

    def summarize_file(self, content: str, file_path: Path) -> str:
        """
        Generate a 2-3 sentence summary of a source file.

        Results are cached by content hash so unchanged files are free.

        Args:
            content:   Full file content.
            file_path: Used in the prompt for context.

        Returns:
            Plain-text summary string.
        """
        cache_key = self._content_key(content)
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Truncate very large files to avoid huge prompts
        preview = content[:3000] + ("\n…[truncated]" if len(content) > 3000 else "")

        prompt = _FILE_SUMMARY_PROMPT.format(
            file_path=str(file_path),
            content_preview=preview,
        )

        try:
            summary = self._call_llm(prompt, max_tokens=150)
        except Exception as exc:
            logger.warning(f"Summary generation failed for {file_path.name}: {exc}")
            summary = f"Source file: {file_path.name}"

        self._cache[cache_key] = summary
        self._save_cache()
        logger.debug(f"Summarised {file_path.name}: {summary[:60]} …")
        return summary

    def summarize_repo(self, file_summaries: dict[str, str]) -> str:
        """
        Generate a high-level codebase overview from individual file summaries.

        Args:
            file_summaries: Dict mapping file_path → summary string.

        Returns:
            Plain-text repo overview.
        """
        summaries_text = "\n".join(
            f"- {path}: {summary}"
            for path, summary in list(file_summaries.items())[:50]  # Cap at 50 files
        )
        prompt = _REPO_SUMMARY_PROMPT.format(file_summaries=summaries_text)

        try:
            overview = self._call_llm(prompt, max_tokens=300)
        except Exception as exc:
            logger.warning(f"Repo summary generation failed: {exc}")
            overview = f"Codebase with {len(file_summaries)} files."

        logger.info(f"Repo summary: {overview[:80]} …")
        return overview

    def build_summary_documents(
        self,
        file_summaries: dict[str, str],
        repo_summary: str,
    ) -> list[dict]:
        """
        Build ChromaDB-ready dicts for all summary documents.

        These are returned as dicts (not CodeDocuments) because they have
        a different doc_type — the indexer stores them separately.

        Returns:
            List of dicts with keys: content, metadata, doc_id
        """
        import hashlib
        docs = []

        # Per-file summary chunks
        for file_path, summary in file_summaries.items():
            doc_id = hashlib.sha256(f"summary:{file_path}".encode()).hexdigest()[:32]
            docs.append({
                "content": f"[FILE SUMMARY] {file_path}\n{summary}",
                "metadata": {
                    "doc_type": "file_summary",
                    "file_path": file_path,
                    "language": "summary",
                },
                "doc_id": doc_id,
            })

        # Repo-level summary
        repo_id = hashlib.sha256(b"repo_summary").hexdigest()[:32]
        docs.append({
            "content": f"[REPO SUMMARY]\n{repo_summary}",
            "metadata": {"doc_type": "repo_summary", "language": "summary"},
            "doc_id": repo_id,
        })

        return docs
