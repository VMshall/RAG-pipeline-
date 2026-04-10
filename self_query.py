# src/query/self_query.py
#
# WHY:  Users naturally embed filter intent in their questions:
#         "How does the Go scraper handle rate limits?"
#         → implicit filter: language="Go", directory probably contains "scraper"
#
#       Passing the full corpus to the vector DB instead of filtering first
#       means retrieving chunks from Python files when Go was clearly intended.
#       Self-querying extracts these implicit filters and applies them at the
#       DB level — dramatically reducing retrieval noise and hallucinations.
#
# WHAT: SelfQueryExtractor:
#         • extract(query) → ExtractedFilters
#         • ExtractedFilters contains optional: language, directory, file_name
#         • Falls back to no filters on parse failure (never hard-fails)
#
# HOW:  We ask Claude to output a JSON object with the filter fields.
#       JSON is reliably parseable and Claude follows structured output
#       instructions well.  We use Haiku for speed.

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import anthropic
from loguru import logger

from src.config.settings import Settings

_EXTRACT_PROMPT = """\
Extract metadata filters from the user's code question.

Return a JSON object with these optional fields:
  "language":  programming language if mentioned (e.g. "Python", "Go", "TypeScript")
  "directory": folder/module name if mentioned (e.g. "auth", "scraper", "api")
  "file_name": specific filename if mentioned (e.g. "retry.py", "parser.ts")

If a field is not clearly implied, omit it.
Output ONLY valid JSON — no markdown, no explanation.

Examples:
  Q: "How does the Go retry logic work?"
  → {{"language": "Go"}}

  Q: "What does the auth module do?"
  → {{"directory": "auth"}}

  Q: "Explain the parseASTNode function in parser.py"
  → {{"file_name": "parser.py"}}

  Q: "How does error handling work in the TypeScript scraper?"
  → {{"language": "TypeScript", "directory": "scraper"}}

  Q: "What does this codebase do?"
  → {{}}

User question: {query}"""


@dataclass
class ExtractedFilters:
    """
    Metadata filters extracted from a user query.

    Each field maps to a ChromaDB `where` clause filter.
    None means "no filter for this dimension".
    """

    language: Optional[str] = None
    directory: Optional[str] = None
    file_name: Optional[str] = None
    raw_query: str = field(default="")  # The cleaned query without filter hints

    def to_chroma_where(self) -> Optional[dict]:
        """
        Convert to a ChromaDB `where` filter dict.

        Returns None if no filters were extracted (no filtering needed).
        For multiple filters, uses $and.
        """
        clauses: list[dict] = []

        if self.language:
            clauses.append({"language": self.language})
        if self.directory:
            # directory is stored as string — use $contains simulation via exact match
            # In production, you'd use $contains if your ChromaDB version supports it
            clauses.append({"directory": self.directory})
        if self.file_name:
            clauses.append({"file_name": self.file_name})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @property
    def has_filters(self) -> bool:
        return any([self.language, self.directory, self.file_name])


class SelfQueryExtractor:
    """
    Extracts structured metadata filters from natural-language queries.

    Applies the filters to ChromaDB before vector search, reducing the
    search space and improving precision.

    Usage:
        extractor = SelfQueryExtractor(settings)
        filters = extractor.extract("How does the Go scraper work?")
        # filters.language == "Go"
        # filters.directory == "scraper"
        # filters.to_chroma_where() == {"$and": [{"language": "Go"}, {"directory": "scraper"}]}
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def extract(self, query: str) -> ExtractedFilters:
        """
        Extract metadata filters from *query* using Claude.

        Returns:
            ExtractedFilters with any detected constraints.
            Returns empty ExtractedFilters on failure (no filters = no risk).
        """
        try:
            response = self._client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=100,
                messages=[{
                    "role": "user",
                    "content": _EXTRACT_PROMPT.format(query=query),
                }],
            )
            raw = response.content[0].text.strip()

            # Strip markdown fences if the model adds them
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()

            parsed = json.loads(raw)

            filters = ExtractedFilters(
                language=parsed.get("language"),
                directory=parsed.get("directory"),
                file_name=parsed.get("file_name"),
                raw_query=query,
            )

            if filters.has_filters:
                logger.info(
                    f"Self-query extracted filters: "
                    f"language={filters.language}, dir={filters.directory}, "
                    f"file={filters.file_name}"
                )
            return filters

        except (json.JSONDecodeError, Exception) as exc:
            logger.debug(f"Self-query extraction failed (non-critical): {exc}")
            return ExtractedFilters(raw_query=query)
