"""
Human-in-the-Loop Escalation Handler.
Supports two modes: "console" (interactive) and "log" (non-blocking).
"""

from rich.console import Console
from rich.panel import Panel
from config import settings
from guardrails.validator import ClassificationOutput

console = Console()


def escalate_to_human(
    query: str,
    classification: ClassificationOutput | None,
) -> str | None:
    """
    Escalate a low-confidence query to a human reviewer.

    In 'console' mode: pauses and asks the human in the terminal.
    In 'log' mode: logs the escalation and returns None (non-blocking).
    """
    confidence = classification.confidence if classification else 0.0
    category = classification.category.value if classification else "unknown"
    reasoning = classification.reasoning if classification else "No classification available"

    if settings.HITL_MODE == "console":
        return _console_escalation(query, category, confidence, reasoning)
    else:
        return _log_escalation(query, category, confidence, reasoning)


def _console_escalation(
    query: str, category: str, confidence: float, reasoning: str
) -> str | None:
    """Interactive console-based HITL."""
    console.print()
    console.print(
        Panel(
            f"[bold yellow]HITL ESCALATION[/bold yellow]\n\n"
            f"[bold]Query:[/bold] {query}\n\n"
            f"[bold]Auto-Classification:[/bold] {category} "
            f"(confidence: {confidence:.2f})\n"
            f"[bold]Reasoning:[/bold] {reasoning}\n\n"
            f"The system confidence is below the threshold "
            f"({settings.CONFIDENCE_THRESHOLD}). Human review required.",
            title="Human-in-the-Loop",
            border_style="yellow",
        )
    )

    console.print("\n[bold]Options:[/bold]")
    console.print("  1. Accept the auto-classification and continue")
    console.print("  2. Override the classification (you provide the correct category)")
    console.print("  3. Provide a manual answer directly")
    console.print("  4. Skip (flag for later review)\n")

    choice = console.input("[bold cyan]Your choice (1-4): [/bold cyan]").strip()

    if choice == "1":
        return f"Human accepted auto-classification: {category}"
    elif choice == "2":
        override = console.input("[bold cyan]Enter correct category: [/bold cyan]").strip()
        return f"Human overrode classification to: {override}"
    elif choice == "3":
        answer = console.input("[bold cyan]Enter your answer: [/bold cyan]").strip()
        return f"Human-provided answer: {answer}"
    else:
        return None


def _log_escalation(
    query: str, category: str, confidence: float, reasoning: str
) -> str | None:
    """Non-blocking log-based HITL."""
    console.print()
    console.print(
        Panel(
            f"[bold yellow]HITL ESCALATION (Log Mode)[/bold yellow]\n\n"
            f"[bold]Query:[/bold] {query}\n"
            f"[bold]Auto-Classification:[/bold] {category} "
            f"(confidence: {confidence:.2f})\n"
            f"[bold]Reasoning:[/bold] {reasoning}\n\n"
            f"[dim]Flagged for human review. Processing continues with "
            f"best-effort auto-classification.[/dim]",
            title="HITL Log",
            border_style="dim yellow",
        )
    )
    return None
