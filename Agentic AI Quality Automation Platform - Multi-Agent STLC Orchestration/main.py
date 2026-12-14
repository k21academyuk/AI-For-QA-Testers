"""
Agentic AI Quality Automation Platform — Main Entry Point.

Usage:
    # Interactive mode (type queries one by one)
    python main.py

    # Single query mode
    python main.py --query "How should I set up regression testing for a microservices app?"

    # Run test suite
    python main.py --test

    # Rebuild the FAISS knowledge base index
    python main.py --ingest
"""

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import settings
from utils.tracing import setup_tracing
from agents.supervisor import run_query
from guardrails.validator import OrchestratorOutput

console = Console()


def preflight_check(skip_llm: bool = False):
    """Validate environment before running. Gives clear errors instead of cryptic crashes."""
    env_file = Path(__file__).resolve().parent / ".env"
    if not env_file.exists():
        console.print(
            "[bold red]ERROR:[/bold red] No .env file found.\n"
            "  Run: [bold]cp .env.example .env[/bold]\n"
            "  Then edit .env and add your API key(s)."
        )
        sys.exit(1)

    if not skip_llm and not settings.OPENAI_API_KEY:
        console.print(
            "[bold red]ERROR:[/bold red] OPENAI_API_KEY is not set in .env\n"
            "  An OpenAI key is required for embeddings (FAISS), even when using Anthropic as LLM.\n"
            "  Get one at: https://platform.openai.com/api-keys"
        )
        sys.exit(1)

    if not skip_llm and settings.LLM_PROVIDER == "anthropic" and not settings.ANTHROPIC_API_KEY:
        console.print(
            "[bold red]ERROR:[/bold red] LLM_PROVIDER is set to 'anthropic' but ANTHROPIC_API_KEY is empty.\n"
            "  Either add your Anthropic key to .env, or change LLM_PROVIDER to 'openai'."
        )
        sys.exit(1)

    faiss_index = settings.FAISS_INDEX_DIR / "index.faiss"
    if not skip_llm and not faiss_index.exists():
        console.print(
            "[bold yellow]WARNING:[/bold yellow] FAISS index not found.\n"
            "  Run [bold]python main.py --ingest[/bold] first to build the knowledge base.\n"
            "  (Queries that don't use RAG retrieval will still work.)"
        )


def print_banner():
    console.print(
        Panel(
            "[bold cyan]Agentic AI Quality Automation Platform[/bold cyan]\n"
            "[dim]Multi-Agent STLC Orchestration System[/dim]\n\n"
            f"LLM Provider: [bold]{settings.LLM_PROVIDER}[/bold]  |  "
            f"HITL Mode: [bold]{settings.HITL_MODE}[/bold]  |  "
            f"Confidence Threshold: [bold]{settings.CONFIDENCE_THRESHOLD}[/bold]",
            title="QA Agent Platform",
            border_style="cyan",
        )
    )


def print_result(result: OrchestratorOutput):
    """Pretty-print the orchestrator output."""
    console.print()

    # Classification table
    table = Table(title="Classification", show_header=True, border_style="blue")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Category", result.classification.category.value)
    table.add_row("Confidence", f"{result.classification.confidence:.2f}")
    table.add_row("Reasoning", result.classification.reasoning)
    table.add_row("Routed To", result.classification.suggested_agent.value)
    console.print(table)

    # Agent response
    console.print()
    console.print(
        Panel(
            Markdown(result.agent_response),
            title="Agent Response",
            border_style="green",
        )
    )

    # Metadata
    if result.sources:
        console.print(f"\n[dim]Sources: {', '.join(result.sources)}[/dim]")
    if result.escalated_to_human:
        console.print("[bold yellow]Escalated to human reviewer[/bold yellow]")
    if result.guardrails_applied:
        console.print(f"[dim]Guardrails: {' | '.join(result.guardrails_applied)}[/dim]")
    console.print()


def interactive_mode():
    """Run in interactive REPL mode."""
    print_banner()
    console.print("\n[dim]Type your QA query and press Enter. Type 'quit' to exit.[/dim]\n")

    while True:
        try:
            query = console.input("[bold cyan]Query>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not query or query.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        with console.status("[bold green]Processing through agent pipeline..."):
            result = run_query(query)

        print_result(result)


def single_query_mode(query: str):
    """Process a single query and exit."""
    print_banner()
    console.print(f"\n[bold]Query:[/bold] {query}\n")

    with console.status("[bold green]Processing through agent pipeline..."):
        result = run_query(query)

    print_result(result)

    # Also print JSON for programmatic consumption
    console.print(
        Panel(
            result.model_dump_json(indent=2),
            title="Raw JSON Output",
            border_style="dim",
        )
    )


def run_test_suite():
    """Run the built-in test scenarios."""
    test_file = Path(__file__).parent / "tests" / "sample_queries.json"
    if not test_file.exists():
        console.print("[red]Test file not found. Run from project root.[/red]")
        return

    with open(test_file) as f:
        test_cases = json.load(f)

    console.print(f"\n[bold]Running {len(test_cases)} test scenarios...[/bold]\n")

    results = {"correct": 0, "incorrect": 0, "errors": 0}

    for i, tc in enumerate(test_cases, 1):
        query = tc["query"]
        expected = tc["expected_category"]

        try:
            with console.status(f"[{i}/{len(test_cases)}] Testing..."):
                result = run_query(query)

            actual = result.classification.category.value
            match = actual == expected
            status = "[green]PASS[/green]" if match else "[red]FAIL[/red]"

            if match:
                results["correct"] += 1
            else:
                results["incorrect"] += 1

            console.print(
                f"  {status} [{i}] expected={expected}, got={actual}, "
                f"conf={result.classification.confidence:.2f} | {query[:60]}..."
            )

        except Exception as e:
            results["errors"] += 1
            console.print(f"  [red]ERROR[/red] [{i}] {str(e)[:80]} | {query[:60]}...")

    total = len(test_cases)
    precision = results["correct"] / max(total - results["errors"], 1) * 100
    console.print(
        f"\n[bold]Results: {results['correct']}/{total} correct "
        f"({precision:.1f}% precision), "
        f"{results['incorrect']} misclassified, "
        f"{results['errors']} errors[/bold]"
    )


def ingest_mode():
    """Rebuild the FAISS index from knowledge base documents."""
    from knowledge_base.ingest import ingest_documents

    console.print("[bold]Rebuilding FAISS knowledge base index...[/bold]")
    ingest_documents()
    console.print("[green]Done.[/green]")


def main():
    parser = argparse.ArgumentParser(
        description="Agentic AI Quality Automation Platform"
    )
    parser.add_argument("--query", "-q", type=str, help="Single query to process")
    parser.add_argument("--test", "-t", action="store_true", help="Run test suite")
    parser.add_argument(
        "--ingest", "-i", action="store_true", help="Rebuild FAISS index"
    )

    args = parser.parse_args()

    # Preflight checks (skip LLM check for unit-test-only runs)
    preflight_check(skip_llm=False)

    # Setup tracing (optional)
    tracing_active = setup_tracing()
    if tracing_active:
        console.print("[dim]LangSmith tracing: active[/dim]")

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
