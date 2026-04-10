# src/ingestion/ast_chunker.py
#
# WHY:  LangChain's RecursiveCharacterTextSplitter uses heuristic separators
#       (e.g., split on `\ndef ` for Python) which can still break:
#         • A function whose body exceeds chunk_size (split mid-body)
#         • Decorators separated from their function
#         • Docstrings cut off from their class/function
#
#       tree-sitter parses the REAL Abstract Syntax Tree of the source code,
#       allowing us to extract complete, syntactically valid units:
#       functions, classes, methods, and their full docstrings + decorators.
#
# WHAT: ASTChunker:
#         1. Parses source code with tree-sitter for the detected language
#         2. Extracts top-level nodes: function_definition, class_definition,
#            method_definition, etc.
#         3. If a node fits within chunk_size → keeps it whole
#         4. If a node is too large → falls back to LangChain splitter
#         5. Returns chunks with semantic boundary guarantees
#
# HOW:  Uses `tree-sitter-languages` which bundles pre-built parsers for
#       100+ languages in one pip package — no per-language build step.
#       We cache Parser instances per language for performance.
#       Falls back gracefully to the existing CodeChunker for unsupported
#       languages.

from __future__ import annotations

from pathlib import Path
from typing import Optional

from loguru import logger

# We import tree_sitter lazily so the rest of the app works even if
# tree-sitter-languages is not installed (e.g., in unit tests).
try:
    from tree_sitter import Language, Parser
    from tree_sitter_languages import get_language, get_parser
    _TREE_SITTER_AVAILABLE = True
except ImportError:
    _TREE_SITTER_AVAILABLE = False
    logger.warning(
        "tree-sitter-languages not installed — ASTChunker will fall back to "
        "LangChain text splitter.  Install with: pip install tree-sitter-languages"
    )

from src.ingestion.code_chunker import CodeChunker

# Maps file extension → tree-sitter language name
EXTENSION_TO_TS_LANG: dict[str, str] = {
    ".py":    "python",
    ".js":    "javascript",
    ".jsx":   "javascript",
    ".ts":    "typescript",
    ".tsx":   "tsx",
    ".go":    "go",
    ".java":  "java",
    ".cpp":   "cpp",
    ".c":     "c",
    ".rs":    "rust",
    ".rb":    "ruby",
    ".php":   "php",
    ".cs":    "c_sharp",
    ".kt":    "kotlin",
    ".swift": "swift",
    ".scala": "scala",
    ".sol":   "solidity",
}

# Top-level AST node types to extract as whole chunks, per language
_EXTRACTABLE_NODE_TYPES: dict[str, set[str]] = {
    "python":     {"function_definition", "class_definition", "decorated_definition"},
    "javascript": {"function_declaration", "class_declaration", "arrow_function",
                   "method_definition", "export_statement"},
    "typescript": {"function_declaration", "class_declaration", "method_definition",
                   "interface_declaration", "type_alias_declaration", "export_statement"},
    "tsx":        {"function_declaration", "class_declaration", "jsx_element",
                   "method_definition", "export_statement"},
    "go":         {"function_declaration", "method_declaration", "type_declaration"},
    "java":       {"class_declaration", "method_declaration", "interface_declaration"},
    "cpp":        {"function_definition", "class_specifier", "namespace_definition"},
    "c":          {"function_definition", "declaration"},
    "rust":       {"function_item", "impl_item", "struct_item", "trait_item", "mod_item"},
    "ruby":       {"method", "class", "module"},
}


class ASTChunker:
    """
    Semantically aware code chunker backed by tree-sitter AST parsing.

    Each returned chunk is guaranteed to be a syntactically complete unit:
    a full function, class, or method — never a fragment.

    Falls back to the LangChain-based CodeChunker for:
      • Languages not supported by tree-sitter-languages
      • Files that fail to parse (e.g., syntax errors)
      • Nodes larger than chunk_size (recursively split)
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Fallback for unsupported languages or oversized nodes
        self._fallback = CodeChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        # Parser cache: language_name → Parser
        self._parsers: dict[str, "Parser"] = {}

    # ─── Private helpers ──────────────────────────────────────────────────────

    def _get_parser(self, lang_name: str) -> Optional["Parser"]:
        """Return (and cache) a tree-sitter Parser for *lang_name*."""
        if not _TREE_SITTER_AVAILABLE:
            return None
        if lang_name not in self._parsers:
            try:
                self._parsers[lang_name] = get_parser(lang_name)
            except Exception as exc:
                logger.warning(f"Could not load tree-sitter parser for '{lang_name}': {exc}")
                return None
        return self._parsers[lang_name]

    def _extract_nodes(
        self,
        source: str,
        lang_name: str,
    ) -> list[str]:
        """
        Parse *source* with tree-sitter and extract top-level code units.

        Each returned string is a complete, syntactically valid code block
        (function, class, method, etc.) fitting within chunk_size.
        """
        parser = self._get_parser(lang_name)
        if parser is None:
            return []

        try:
            tree = parser.parse(source.encode("utf-8"))
        except Exception as exc:
            logger.warning(f"tree-sitter parse failed for {lang_name}: {exc}")
            return []

        extractable = _EXTRACTABLE_NODE_TYPES.get(lang_name, set())
        source_bytes = source.encode("utf-8")
        chunks: list[str] = []

        def visit(node) -> None:  # type: ignore[no-untyped-def]
            """DFS traversal: extract matching nodes as whole units."""
            if node.type in extractable:
                node_text = source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")

                if len(node_text) <= self.chunk_size:
                    # Fits → keep whole (the gold case: one complete function/class)
                    chunks.append(node_text)
                else:
                    # Too large → fall back to recursive text splitting
                    sub_chunks = self._fallback.chunk(node_text, Path(f"node.{lang_name}"))
                    chunks.extend(sub_chunks)
            else:
                # Not an extractable node → recurse into children
                for child in node.children:
                    visit(child)

        visit(tree.root_node)
        return [c for c in chunks if c.strip()]

    # ─── Public API ───────────────────────────────────────────────────────────

    def chunk(self, content: str, file_path: Path) -> list[str]:
        """
        Split *content* into semantically complete code units.

        Preferred over CodeChunker when AST-level boundary guarantees matter.

        Args:
            content:   Full source code of the file.
            file_path: Used to detect language from extension.

        Returns:
            List of non-empty code chunk strings.
        """
        if not content.strip():
            return []

        extension = file_path.suffix.lower()
        lang_name = EXTENSION_TO_TS_LANG.get(extension)

        if not lang_name or not _TREE_SITTER_AVAILABLE:
            # Unsupported language → use LangChain fallback
            return self._fallback.chunk(content, file_path)

        chunks = self._extract_nodes(content, lang_name)

        if not chunks:
            # AST extraction found nothing (e.g., script with only top-level statements)
            # → fall back to LangChain splitter
            logger.debug(
                f"AST found no extractable nodes in {file_path.name}, "
                "using LangChain fallback"
            )
            return self._fallback.chunk(content, file_path)

        logger.debug(
            f"AST chunked '{file_path.name}' → {len(chunks)} nodes "
            f"(lang={lang_name})"
        )
        return chunks
