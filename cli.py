#!/usr/bin/env python3
# cli.py
#
# WHY:  A CLI makes the RAG pipeline usable without running a web server.
#       During development, `python cli.py index ./my-repo` and
#       `python cli.py query "How does X work?"` is much faster than
#       hitting a REST API.
#
# WHAT: Three commands:
#         index  — index a directory into ChromaDB
#         query  — ask a question and print the streamed answer
#         stats  — show collection statistics
#
# HOW:  Typer (built on Click) provides argument parsing and --help docs.
#       Rich provides coloured, formatted terminal output.
#       We import the same pipeline objects used by the API so there's
#       no code duplication between the CLI and HTTP paths.

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich import print as rprint

# Add project root to Python path so `src.*` imports work
sys.path.insert(0, str(Path(__file__).parent))

app = typer.Typer(
    name="code-rag",
    help="🔍 Code RAG Assistant — semantic code search & Q&A powered by Claude",
    rich_markup_mode="rich",
    no_args_is_help=True,
)
console = Console()


def _get_pipeline_objects():
    """
    Lazy import to avoid loading heavy models on CLI help.
    WHY: get_rag_pipeline() now passes the BM25Store singleton so --hybrid works.
    """
    from src.api.dependencies import (
        get_rag_pipeline, get_indexing_pipeline,
        get_vector_store, get_bm25_store,
    )
    # Ensure the BM25 store is wired before the pipeline is used
    _ = get_bm25_store()
    return get_rag_pipeline(), get_indexing_pipeline(), get_vector_store()


# ─── Commands ─────────────────────────────────────────────────────────────────

@app.command()
def index(
    directory: str = typer.Argument(
        ..., help="Path to the codebase directory to index"
    ),
    reset: bool = typer.Option(
        False, "--reset", "-r",
        help="Wipe existing index before indexing",
    ),
) -> None:
    """
    [bold green]Index[/bold green] a codebase into ChromaDB.

    Example:
        code-rag index ./my-project
        code-rag index /home/user/repos/api --reset
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        rprint(f"[red]Error:[/red] Directory not found: {dir_path}")
        raise typer.Exit(1)

    _, indexing_pipeline, _ = _get_pipeline_objects()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(f"Indexing [cyan]{dir_path}[/cyan] …", total=None)
        stats = indexing_pipeline.index(root_dir=dir_path, reset=reset)
        progress.remove_task(task)

    # Display results table
    table = Table(title="✅ Indexing Complete", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="dim")
    table.add_column("Value", style="bold")

    table.add_row("Files found",    str(stats["files_found"]))
    table.add_row("Files indexed",  str(stats["files_indexed"]))
    table.add_row("Files failed",   str(stats["files_failed"]))
    table.add_row("Chunks indexed", str(stats["chunks_indexed"]))
    table.add_row("Duration",       f"{stats['duration_seconds']}s")

    console.print(table)


@app.command()
def query(
    question: str = typer.Argument(..., help="Your question about the codebase"),
    language: Optional[str] = typer.Option(
        None, "--language", "-l",
        help="Filter by language (Python, TypeScript, Go, …)",
    ),
    no_mmr: bool = typer.Option(
        False, "--no-mmr",
        help="Use pure similarity search instead of MMR",
    ),
    hybrid: bool = typer.Option(
        False, "--hybrid/--no-hybrid",
        help="BM25 + vector RRF fusion (requires BM25 to be built after indexing)",
    ),
    agent_fallback: bool = typer.Option(
        False, "--agent-fallback",
        help="Route to multi-hop agent when top retrieved chunk confidence is low",
    ),
    confidence: float = typer.Option(
        0.35, "--confidence",
        help="Agent fallback fires when top-chunk score is below this threshold",
    ),
    show_sources: bool = typer.Option(
        True, "--sources/--no-sources",
        help="Print source file names below the answer",
    ),
) -> None:
    """
    [bold green]Query[/bold green] the indexed codebase with a natural-language question.

    Examples:
        code-rag query "How does authentication work?"
        code-rag query "Find ERR_INSUFFICIENT_FUNDS" --hybrid
        code-rag query "Trace the full auth flow" --agent-fallback
        code-rag query "Explain retry logic" --language Python --hybrid
    """
    rag_pipeline, _, _ = _get_pipeline_objects()

    console.print(
        Panel(
            f"[bold]{question}[/bold]",
            title="[cyan]Query[/cyan]",
            border_style="cyan",
        )
    )

    # --agent-fallback: use blocking query() so we can read via_agent
    if agent_fallback:
        with Progress(SpinnerColumn(), TextColumn("Running RAG + agent fallback …"),
                      console=console, transient=True) as progress:
            progress.add_task("", total=None)
            response = rag_pipeline.query(
                question=question, language_filter=language,
                use_mmr=not no_mmr, use_hybrid=hybrid,
                use_agent_fallback=True,
                agent_confidence_threshold=confidence,
            )
        if show_sources and response.sources:
            source_table = Table(show_header=False, box=None, padding=(0, 1))
            source_table.add_column("", style="dim")
            source_table.add_column("", style="cyan")
            for chunk in response.sources:
                source_table.add_row("📄", chunk.file_path)
            title = "[dim]Sources (agent)[/dim]" if response.via_agent else "[dim]Sources[/dim]"
            console.print(Panel(source_table, title=title, border_style="dim"))
        if response.via_agent:
            console.print("[dim italic]↳ routed to multi-hop agent[/dim italic]")
        console.print("\n[bold green]Answer[/bold green]\n")
        print(response.answer)
        console.print()
        return

    # Standard streaming path
    with Progress(SpinnerColumn(), TextColumn("Retrieving relevant code chunks …"),
                  console=console, transient=True) as progress:
        progress.add_task("", total=None)
        token_stream, chunks = rag_pipeline.query_stream(
            question=question, language_filter=language,
            use_mmr=not no_mmr, use_hybrid=hybrid,
        )

    if show_sources and chunks:
        source_table = Table(show_header=False, box=None, padding=(0, 1))
        source_table.add_column("", style="dim")
        source_table.add_column("", style="cyan")
        for chunk in chunks:
            source_table.add_row("📄", chunk.file_path)
        console.print(Panel(source_table, title="[dim]Sources[/dim]", border_style="dim"))

    console.print("\n[bold green]Answer[/bold green]\n")
    full_answer: list[str] = []
    for token in token_stream:
        print(token, end="", flush=True)
        full_answer.append(token)
    print()
    console.print()


@app.command()
def agent(
    question: str = typer.Argument(..., help="Complex multi-hop question"),
    repo_root: Optional[str] = typer.Option(None, "--repo-root", "-r",
        help="Path to repo root (enables read_file tool)"),
    max_iterations: int = typer.Option(6, "--max-iterations", "-n",
        help="Max tool-call loops"),
) -> None:
    """
    [bold green]Agent[/bold green] — autonomous multi-hop code query.

    Calls search_code, grep_exact, read_file, find_references in a loop
    until it has enough context to answer a complex question.

    Examples:
        code-rag agent "Where is the DB pool initialised?"
        code-rag agent "Trace all callers of hash_password" --repo-root ./
    """
    from pathlib import Path as _Path
    from src.pipeline.agent import CodeAgent

    rag_pipeline, _, _ = _get_pipeline_objects()
    root = _Path(repo_root) if repo_root else None

    console.print(Panel(f"[bold]{question}[/bold]",
                        title="[magenta]Agent Query[/magenta]", border_style="magenta"))

    with Progress(SpinnerColumn(), TextColumn("Agent running tool calls …"),
                  console=console, transient=True) as progress:
        progress.add_task("", total=None)
        code_agent = CodeAgent(rag_pipeline.settings, rag_pipeline.vector_store, repo_root=root)
        result = code_agent.run(question, max_iterations=max_iterations)

    if result.tool_calls:
        tool_table = Table(show_header=True, header_style="bold dim", box=None, padding=(0, 1))
        tool_table.add_column("Iter", style="dim", width=4)
        tool_table.add_column("Tool", style="cyan")
        tool_table.add_column("Input", style="dim")
        for tc in result.tool_calls:
            tool_table.add_row(str(tc["iteration"]), tc["tool"], str(tc.get("input", ""))[:60])
        console.print(Panel(tool_table,
                            title=f"[dim]Tool calls ({len(result.tool_calls)})[/dim]",
                            border_style="dim"))

    console.print(f"\n[bold green]Answer[/bold green] [dim]({result.iterations} iterations)[/dim]\n")
    print(result.answer)
    console.print()


@app.command()
def stats() -> None:
    """
    [bold green]Show[/bold green] ChromaDB collection statistics.
    """
    _, _, vector_store = _get_pipeline_objects()
    data = vector_store.get_stats()

    table = Table(title="📊 Index Statistics", show_header=True, header_style="bold magenta")
    table.add_column("Field", style="dim")
    table.add_column("Value", style="bold")

    table.add_row("Collection", data["collection_name"])
    table.add_row("Total chunks", str(data["total_chunks"]))

    console.print(table)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Validate ANTHROPIC_API_KEY early so the error is clear
    if not os.getenv("ANTHROPIC_API_KEY"):
        rprint(
            "[red]Error:[/red] ANTHROPIC_API_KEY environment variable is not set.\n"
            "Copy [dim].env.example[/dim] → [dim].env[/dim] and fill in your key."
        )
        raise SystemExit(1)

    app()
