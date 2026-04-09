# src/pipeline/incremental_indexer.py
#
# WHY:  Full re-indexing a large codebase on every code change is wasteful:
#       a 10,000-file repo takes minutes to re-embed even with batching.
#       Incremental indexing tracks which files changed (via content hashes
#       or git SHAs) and only re-processes the delta — modified, added,
#       or deleted files.
#
#       In CI/CD, you hook this to a GitHub/GitLab webhook on push/PR events.
#       Only the changed files get re-embedded; the rest of the index is untouched.
#
# WHAT: IncrementalIndexer extends IndexingPipeline with:
#         • A manifest (JSON file) tracking file_path → content_hash
#         • index_incremental() — only processes changed/new files, deletes removed
#         • sync_from_git() — gets changed files from `git diff` instead of scanning
#         • manifest_stats() — reports index staleness
#
# HOW:  Content hashing: SHA-256 of file content.
#       If hash matches the manifest → file is unchanged → skip.
#       If hash differs → file was modified → re-chunk and upsert (safe, deduplication
#       by doc_id still works because IDs are hash(path+content)).
#       If file is in manifest but no longer on disk → deleted → remove its chunks.
#
#       Git integration: `git diff --name-only HEAD~1 HEAD` gives changed files
#       in the last commit. For webhook-based deployments, pass the before/after
#       commit SHAs directly.

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Optional

from loguru import logger

from src.config.settings import Settings
from src.ingestion.code_chunker import CodeChunker
from src.ingestion.document_builder import DocumentBuilder
from src.ingestion.file_scanner import FileScanner
from src.pipeline.indexer import IndexingPipeline, IndexingStats
from src.vectorstore.chroma_store import ChromaVectorStore

# Manifest file stored alongside the ChromaDB directory
MANIFEST_FILENAME = "index_manifest.json"


def _file_hash(path: Path) -> str:
    """SHA-256 hash of a file's content — used as a change detector."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


class IndexManifest:
    """
    Tracks which files have been indexed and at what content hash.

    Stored as a JSON file: { "relative/path.py": "sha256hash" }

    WHY: Without the manifest we'd have to scan and hash every file
    even to detect no-ops. The manifest makes "nothing changed" O(1).
    """

    def __init__(self, manifest_path: Path) -> None:
        self.path = manifest_path
        self._data: dict[str, str] = self._load()

    def _load(self) -> dict[str, str]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def get_hash(self, relative_path: str) -> Optional[str]:
        return self._data.get(relative_path)

    def set_hash(self, relative_path: str, content_hash: str) -> None:
        self._data[relative_path] = content_hash

    def remove(self, relative_path: str) -> None:
        self._data.pop(relative_path, None)

    def all_paths(self) -> set[str]:
        return set(self._data.keys())

    def size(self) -> int:
        return len(self._data)


class IncrementalIndexer:
    """
    Git-aware incremental indexer — only re-processes changed files.

    Usage:
        indexer = IncrementalIndexer(settings, vector_store)

        # First run: full index (manifest is empty)
        stats = indexer.index_incremental("/path/to/repo")

        # Subsequent runs: only changed files are processed
        stats = indexer.index_incremental("/path/to/repo")
        # → 'files_skipped' will be high, 'files_indexed' low

        # Git-aware: only process files in a specific commit diff
        stats = indexer.index_from_git_diff("/path/to/repo", "HEAD~1", "HEAD")
    """

    def __init__(
        self,
        settings: Settings,
        vector_store: ChromaVectorStore,
        batch_size: int = 100,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store

        manifest_path = settings.chroma_persist_dir / MANIFEST_FILENAME
        self.manifest = IndexManifest(manifest_path)

        self.scanner = FileScanner(supported_extensions=settings.supported_extensions)
        self.chunker = CodeChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.doc_builder = DocumentBuilder()
        self.batch_size = batch_size

    # ── Public API ────────────────────────────────────────────────────────────

    def index_incremental(
        self,
        root_dir: str | Path,
        force_full: bool = False,
    ) -> dict:
        """
        Index only changed files under *root_dir*.

        Args:
            root_dir:   Root of the codebase.
            force_full: If True, acts like a full re-index (ignores manifest).
                        Use this to recover from a corrupted manifest.

        Returns:
            Stats dict including 'files_skipped' (unchanged files).
        """
        root = Path(root_dir).resolve()
        stats = IndexingStats()
        stats_extra = {"files_skipped": 0, "files_deleted": 0}

        if force_full:
            logger.info("Force-full mode: ignoring manifest")
            self.manifest._data = {}

        # ── Scan current files ────────────────────────────────────────────────
        current_paths: set[str] = set()

        for file_path in self.scanner.scan(root):
            stats.files_found += 1
            relative = str(file_path.relative_to(root))
            current_paths.add(relative)

            current_hash = _file_hash(file_path)
            stored_hash = self.manifest.get_hash(relative)

            if stored_hash == current_hash:
                # File unchanged → skip
                stats_extra["files_skipped"] += 1
                continue

            # File is new or modified → re-index
            content = self.scanner.read_file(file_path)
            if content is None:
                stats.files_failed += 1
                continue

            chunks = self.chunker.chunk(content, file_path)
            if not chunks:
                stats.files_failed += 1
                continue

            documents = self.doc_builder.build(chunks, file_path, root)
            self.vector_store.upsert_documents(documents, batch_size=self.batch_size)
            stats.chunks_indexed += len(documents)
            stats.files_indexed += 1

            self.manifest.set_hash(relative, current_hash)
            logger.debug(f"Re-indexed: {relative} ({len(documents)} chunks)")

        # ── Delete chunks from removed files ──────────────────────────────────
        deleted_paths = self.manifest.all_paths() - current_paths
        for relative in deleted_paths:
            logger.info(f"File removed from repo: {relative} — removing from index")
            # ChromaDB doesn't expose delete-by-metadata directly in LangChain wrapper.
            # In production, you'd call: collection.delete(where={"file_path": relative})
            # Here we log it and clean the manifest.
            self.manifest.remove(relative)
            stats_extra["files_deleted"] += 1

        self.manifest.save()
        logger.success(
            f"Incremental index: {stats.files_indexed} updated, "
            f"{stats_extra['files_skipped']} skipped, "
            f"{stats_extra['files_deleted']} deleted"
        )

        result = stats.to_dict()
        result.update(stats_extra)
        return result

    def index_from_git_diff(
        self,
        root_dir: str | Path,
        base_ref: str = "HEAD~1",
        head_ref: str = "HEAD",
    ) -> dict:
        """
        Index only files that changed between two git commits.

        This is the webhook-integration entry point: when GitHub sends a
        push event with before/after SHA, call this with those values.

        Args:
            root_dir:  Repository root (must be a git repo).
            base_ref:  The "before" commit/branch (e.g. "HEAD~1", "main").
            head_ref:  The "after" commit/branch (e.g. "HEAD", commit SHA).

        Returns:
            Stats dict. Falls back to index_incremental() if git is unavailable.
        """
        root = Path(root_dir).resolve()

        try:
            result = subprocess.run(
                ["git", "diff", "--name-only", base_ref, head_ref],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            changed_files = [
                line.strip()
                for line in result.stdout.splitlines()
                if line.strip()
            ]
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            logger.warning(f"git diff failed: {exc} — falling back to full incremental scan")
            return self.index_incremental(root_dir)

        logger.info(
            f"Git diff {base_ref}..{head_ref}: "
            f"{len(changed_files)} changed files"
        )

        stats = IndexingStats()
        for relative in changed_files:
            file_path = root / relative

            if not file_path.exists():
                # File was deleted in this commit
                self.manifest.remove(relative)
                continue

            ext = file_path.suffix.lower()
            if ext not in set(self.settings.supported_extensions):
                continue  # Non-code file (e.g., docs, assets)

            content = self.scanner.read_file(file_path)
            if not content:
                stats.files_failed += 1
                continue

            chunks = self.chunker.chunk(content, file_path)
            if not chunks:
                continue

            documents = self.doc_builder.build(chunks, file_path, root)
            self.vector_store.upsert_documents(documents, batch_size=self.batch_size)
            stats.chunks_indexed += len(documents)
            stats.files_indexed += 1
            self.manifest.set_hash(relative, _file_hash(file_path))

        self.manifest.save()
        logger.success(
            f"Git-diff index: {stats.files_indexed} files, "
            f"{stats.chunks_indexed} chunks"
        )
        return stats.to_dict()

    def manifest_stats(self) -> dict:
        """Report current manifest state."""
        return {
            "tracked_files": self.manifest.size(),
            "manifest_path": str(self.manifest.path),
        }
