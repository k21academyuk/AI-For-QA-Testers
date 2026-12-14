"""
LangGraph Supervisor Agent — orchestrates the multi-agent STLC pipeline.

Flow:
  1. PII Redaction (guardrail)
  2. Intent Classification (classifier agent)
  3. Confidence Check (guardrail)
  4. Route to Specialist Agent (triage / automation / retriever)
  5. HITL Escalation if needed
  6. Compile Final Output
"""

from typing import TypedDict
from langgraph.graph import StateGraph, END

from agents.classifier import classify_query
from agents.triage import triage_bug
from agents.automation import advise_automation
from agents.retriever import retrieve_and_answer
from guardrails.pii_redactor import redact_pii
from guardrails.validator import (
    ClassificationOutput,
    OrchestratorOutput,
    AgentName,
)
from hitl.escalation import escalate_to_human
from config import settings


# --- State Definition ---

class AgentState(TypedDict):
    """State passed through the LangGraph nodes."""
    original_query: str
    cleaned_query: str
    pii_redacted: bool
    pii_types: list[str]
    classification: ClassificationOutput | None
    agent_response: str
    sources: list[str]
    escalated: bool
    guardrails_applied: list[str]
    error: str | None


# --- Node Functions ---

def pii_redaction_node(state: AgentState) -> AgentState:
    """Apply PII redaction guardrail."""
    result = redact_pii(state["original_query"])
    guardrails = list(state.get("guardrails_applied", []))
    if result.redacted_count > 0:
        guardrails.append(f"PII redacted: {result.redacted_count} items ({', '.join(result.redacted_types)})")
    guardrails.append("pii_scan")
    return {
        **state,
        "cleaned_query": result.text,
        "pii_redacted": result.redacted_count > 0,
        "pii_types": result.redacted_types,
        "guardrails_applied": guardrails,
    }


def classification_node(state: AgentState) -> AgentState:
    """Classify the query intent."""
    try:
        classification = classify_query(state["cleaned_query"])
        guardrails = list(state.get("guardrails_applied", []))
        guardrails.append(f"classification_confidence: {classification.confidence:.2f}")
        return {
            **state,
            "classification": classification,
            "guardrails_applied": guardrails,
        }
    except Exception as e:
        return {
            **state,
            "error": f"Classification failed: {str(e)}",
        }


def confidence_check_node(state: AgentState) -> AgentState:
    """Check confidence and decide routing."""
    # This node just passes through; routing logic is in the conditional edge
    classification = state.get("classification")
    if classification and classification.confidence < settings.CONFIDENCE_THRESHOLD:
        guardrails = list(state.get("guardrails_applied", []))
        guardrails.append(
            f"low_confidence_flag: {classification.confidence:.2f} < {settings.CONFIDENCE_THRESHOLD}"
        )
        return {**state, "guardrails_applied": guardrails}
    return state


def triage_node(state: AgentState) -> AgentState:
    """Route to bug triage agent."""
    try:
        result = triage_bug(state["cleaned_query"])
        response = (
            f"**Priority:** {result.priority.value.upper()}\n\n"
            f"**Root Cause Hypothesis:** {result.root_cause_hypothesis}\n\n"
            f"**Recommended Actions:**\n"
            + "\n".join(f"  - {a}" for a in result.recommended_actions)
            + f"\n\n**Affected Components:** {', '.join(result.affected_components)}"
            f"\n\n**Estimated Effort:** {result.estimated_effort}"
        )
        return {**state, "agent_response": response}
    except Exception as e:
        return {**state, "error": f"Triage agent failed: {str(e)}"}


def automation_node(state: AgentState) -> AgentState:
    """Route to test automation agent."""
    try:
        result = advise_automation(state["cleaned_query"])
        response = (
            f"**Test Approach:** {result.test_approach}\n\n"
            f"**Framework Recommendation:** {result.framework_recommendation}\n\n"
            f"**Sample Test Outline:**\n{result.sample_test_outline}\n\n"
            f"**Automation Feasibility:** {result.automation_feasibility}\n\n"
            f"**Coverage Impact:** {result.estimated_coverage_impact}"
        )
        return {**state, "agent_response": response}
    except Exception as e:
        return {**state, "error": f"Automation agent failed: {str(e)}"}


def retriever_node(state: AgentState) -> AgentState:
    """Route to RAG retriever agent."""
    try:
        result = retrieve_and_answer(state["cleaned_query"])
        guardrails = list(state.get("guardrails_applied", []))
        guardrails.append(f"rag_relevance: {result.relevance_score:.3f}")
        return {
            **state,
            "agent_response": result.answer,
            "sources": result.source_documents,
            "guardrails_applied": guardrails,
        }
    except Exception as e:
        return {**state, "error": f"Retriever agent failed: {str(e)}"}


def hitl_node(state: AgentState) -> AgentState:
    """Escalate to human when confidence is low."""
    classification = state.get("classification")
    human_response = escalate_to_human(
        query=state["original_query"],
        classification=classification,
    )
    if human_response:
        return {
            **state,
            "agent_response": f"[HITL Escalation]\n{human_response}",
            "escalated": True,
        }
    return {
        **state,
        "agent_response": "[HITL Escalation] Flagged for human review. No immediate response available.",
        "escalated": True,
    }


def output_node(state: AgentState) -> AgentState:
    """Final output compilation."""
    return state


# --- Routing Logic ---

def route_after_confidence(state: AgentState) -> str:
    """Determine which agent to route to after confidence check."""
    if state.get("error"):
        return "output"

    classification = state.get("classification")
    if not classification:
        return "hitl"

    # Low confidence -> HITL
    if classification.confidence < settings.CONFIDENCE_THRESHOLD:
        return "hitl"

    # Route based on classification
    agent = classification.suggested_agent
    if agent == AgentName.TRIAGE:
        return "triage"
    elif agent == AgentName.AUTOMATION:
        return "automation"
    else:
        return "retriever"


# --- Build the Graph ---

def build_graph() -> StateGraph:
    """Construct the LangGraph supervisor workflow."""
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("pii_redaction", pii_redaction_node)
    workflow.add_node("classification", classification_node)
    workflow.add_node("confidence_check", confidence_check_node)
    workflow.add_node("triage", triage_node)
    workflow.add_node("automation", automation_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("hitl", hitl_node)
    workflow.add_node("output", output_node)

    # Set entry point
    workflow.set_entry_point("pii_redaction")

    # Add edges
    workflow.add_edge("pii_redaction", "classification")
    workflow.add_edge("classification", "confidence_check")

    # Conditional routing after confidence check
    workflow.add_conditional_edges(
        "confidence_check",
        route_after_confidence,
        {
            "triage": "triage",
            "automation": "automation",
            "retriever": "retriever",
            "hitl": "hitl",
            "output": "output",
        },
    )

    # All specialist agents -> output
    workflow.add_edge("triage", "output")
    workflow.add_edge("automation", "output")
    workflow.add_edge("retriever", "output")
    workflow.add_edge("hitl", "output")
    workflow.add_edge("output", END)

    return workflow


def create_app():
    """Compile and return the runnable LangGraph app."""
    workflow = build_graph()
    return workflow.compile()


def run_query(query: str) -> OrchestratorOutput:
    """Run a single query through the full pipeline."""
    app = create_app()

    initial_state: AgentState = {
        "original_query": query,
        "cleaned_query": "",
        "pii_redacted": False,
        "pii_types": [],
        "classification": None,
        "agent_response": "",
        "sources": [],
        "escalated": False,
        "guardrails_applied": [],
        "error": None,
    }

    final_state = app.invoke(initial_state)

    classification = final_state.get("classification")
    if not classification:
        from guardrails.validator import QueryCategory, AgentName

        classification = ClassificationOutput(
            category=QueryCategory.UNKNOWN,
            confidence=0.0,
            reasoning=final_state.get("error", "Classification unavailable"),
            suggested_agent=AgentName.HITL,
        )

    return OrchestratorOutput(
        query=query,
        classification=classification,
        agent_response=final_state.get("agent_response", "No response generated"),
        sources=final_state.get("sources", []),
        escalated_to_human=final_state.get("escalated", False),
        guardrails_applied=final_state.get("guardrails_applied", []),
    )
