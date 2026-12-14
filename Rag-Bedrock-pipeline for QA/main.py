"""
RAG-Based Test Knowledge Retrieval Pipeline — Local Entry Point.

Usage:
    python main.py                          # Interactive mode
    python main.py --query "your question"  # Single query
    python main.py --test                   # Run test suite
    python main.py --ingest                 # Build FAISS index
"""

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import settings
from agents.orchestrator import run_query, OrchestratorResponse

console = Console()


def preflight_check():
    """Validate environment before running."""
    env_file = Path(__file__).resolve().parent / ".env"
    if not env_file.exists():
        console.print(
            "[bold red]ERROR:[/bold red] No .env file found.\n"
            "  Run: [bold]cp .env.example .env[/bold]\n"
            "  Then edit .env and configure your AWS credentials."
        )
        sys.exit(1)

    # Check AWS credentials
    try:
        import boto3
        session = boto3.Session(
            region_name=settings.AWS_REGION,
            profile_name=settings.AWS_PROFILE,
        )
        sts = session.client("sts")
        identity = sts.get_caller_identity()
        console.print(f"[dim]AWS Account: {identity['Account']} | Region: {settings.AWS_REGION}[/dim]")
    except Exception as e:
        console.print(
            f"[bold red]ERROR:[/bold red] AWS credentials not configured.\n"
            f"  Run: [bold]aws configure[/bold]\n"
            f"  Or set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env\n"
            f"  Detail: {e}"
        )
        sys.exit(1)

    # Check FAISS index
    faiss_index = settings.FAISS_INDEX_DIR / "index.faiss"
    if not faiss_index.exists():
        console.print(
            "[bold yellow]WARNING:[/bold yellow] FAISS index not found.\n"
            "  Run [bold]python main.py --ingest[/bold] first to build the knowledge base."
        )

    # Report enabled tools
    tools = []
    tools.append("[green]Internal KB (FAISS)[/green]")
    if settings.YOUTUBE_ENABLED:
        tools.append("[green]YouTube[/green]")
    else:
        tools.append("[dim]YouTube (disabled)[/dim]")
    if settings.WIKIPEDIA_ENABLED:
        tools.append("[green]Wikipedia[/green]")
    else:
        tools.append("[dim]Wikipedia (disabled)[/dim]")
    if settings.TAVILY_API_KEY:
        tools.append("[green]Web Search (Tavily)[/green]")
    else:
        tools.append("[dim]Web Search (no TAVILY_API_KEY)[/dim]")

    console.print(f"[dim]Sources: {' | '.join(tools)}[/dim]")


def print_banner():
    console.print(
        Panel(
            "[bold cyan]RAG-Based Test Knowledge Retrieval Pipeline[/bold cyan]\n"
            "[dim]AWS Bedrock + Multi-Source Tool Agents[/dim]\n\n"
            f"LLM: [bold]{settings.BEDROCK_LLM_MODEL_ID}[/bold]\n"
            f"Embeddings: [bold]{settings.BEDROCK_EMBEDDING_MODEL_ID}[/bold]",
            title="RAG Bedrock Pipeline",
            border_style="cyan",
        )
    )


def print_result(result: OrchestratorResponse):
    """Pretty-print the pipeline output."""
    console.print()

    # Source summary table
    table = Table(title="Sources Retrieved", show_header=True, border_style="blue")
    table.add_column("Source Type", style="bold")
    table.add_column("Count")
    for stype, count in result.source_count.items():
        table.add_row(stype, str(count))
    console.print(table)

    # Answer
    console.print()
    console.print(
        Panel(
            Markdown(result.answer),
            title="Answer (synthesized from all sources)",
            border_style="green",
        )
    )

    # Sources list
    if result.sources_used:
        console.print(f"\n[dim]Sources used: {len(result.sources_used)}[/dim]")
        for s in result.sources_used:
            console.print(f"  [dim]- {s}[/dim]")
    console.print()


def interactive_mode():
    print_banner()
    preflight_check()
    console.print("\n[dim]Type your query and press Enter. Type 'quit' to exit.[/dim]\n")

    while True:
        try:
            query = console.input("[bold cyan]Query>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not query or query.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        with console.status("[bold green]Searching all sources and synthesizing..."):
            result = run_query(query)

        print_result(result)


def single_query_mode(query: str):
    print_banner()
    preflight_check()
    console.print(f"\n[bold]Query:[/bold] {query}\n")

    with console.status("[bold green]Searching all sources and synthesizing..."):
        result = run_query(query)

    print_result(result)

    # JSON output
    console.print(
        Panel(
            json.dumps({
                "query": result.query,
                "answer": result.answer[:500] + "..." if len(result.answer) > 500 else result.answer,
                "sources_used": result.sources_used,
                "source_count": result.source_count,
            }, indent=2),
            title="Raw JSON Output",
            border_style="dim",
        )
    )


def run_test_suite():
    print_banner()
    preflight_check()

    test_file = Path(__file__).parent / "tests" / "sample_queries.json"
    if not test_file.exists():
        console.print("[red]Test file not found.[/red]")
        return

    with open(test_file) as f:
        test_cases = json.load(f)

    console.print(f"\n[bold]Running {len(test_cases)} test queries...[/bold]\n")

    for i, tc in enumerate(test_cases, 1):
        query = tc["query"]
        expected_sources = tc.get("expected_sources", [])

        try:
            with console.status(f"[{i}/{len(test_cases)}] Querying..."):
                result = run_query(query)

            sources_hit = list(result.source_count.keys())
            matched = all(s in sources_hit for s in expected_sources) if expected_sources else True
            status = "[green]PASS[/green]" if matched else "[yellow]PARTIAL[/yellow]"

            console.print(
                f"  {status} [{i}] sources={sources_hit} | {query[:70]}..."
            )

        except Exception as e:
            console.print(f"  [red]ERROR[/red] [{i}] {str(e)[:80]} | {query[:60]}...")

    console.print(f"\n[bold]Test suite complete.[/bold]")


def ingest_mode():
    from knowledge_base.ingest import ingest_documents
    console.print("[bold]Building FAISS index with Bedrock Titan Embeddings...[/bold]")
    preflight_check()
    ingest_documents()
    console.print("[green]Done.[/green]")


def main():
    parser = argparse.ArgumentParser(
        description="RAG-Based Test Knowledge Retrieval Pipeline on AWS Bedrock"
    )
    parser.add_argument("--query", "-q", type=str, help="Single query to process")
    parser.add_argument("--test", "-t", action="store_true", help="Run test suite")
    parser.add_argument("--ingest", "-i", action="store_true", help="Build FAISS index")

    args = parser.parse_args()

    if args.ingest:
        ingest_mode()
    elif args.test:
        run_test_suite()
    elif args.query:
        single_query_mode(args.query)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
